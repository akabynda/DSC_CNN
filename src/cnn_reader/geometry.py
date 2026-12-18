"""Stream final-image geometry, keeping per-line calibration and physical truth out of PointNet."""
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from .common import TYPES

AREA_FIELDS = ("area_px2", "area_frac", "area_axes_frac")
CORNERS = ("tl", "tr", "br", "bl")
FLAGS = ("inside_image", "inside_box", "covered")
VISIBILITY_POLICY = "opaque-blocks-v1"
APPEARANCE_POLICY = "dsc-appearances-v1"


@dataclass(frozen=True, slots=True)
class Oracle:
    """Calibration for a matched line. Corners are TL, TR, BR, BL in image fractions, y up."""

    corners: tuple
    xlim: tuple
    ylim: tuple
    x_unit: str
    y_unit: str
    per_mass: bool
    y_factor: float
    mass_mg: float
    rate_K_per_min: float
    exo_up: bool
    direction: str

    def __post_init__(self):
        if self.x_unit not in ("°C", "K") or self.y_unit not in ("mW", "W/g", "mW/mg", "µV/mg", "a.u."):
            raise ValueError("Invalid axis units")
        if self.per_mass != (self.y_unit == "mW") or self.direction not in ("heating", "cooling"):
            raise ValueError("Inconsistent line calibration")
        if not all(math.isfinite(v) and v > 0 for v in (self.mass_mg, self.rate_K_per_min, self.y_factor)):
            raise ValueError("Invalid mass, scan rate or vertical conversion factor")
        for a, b in (self.xlim, self.ylim):
            if a == b or not math.isfinite(b - a):
                raise ValueError("Degenerate axis limits")
        tl, tr, br, bl = self.corners
        # Affine transforms preserve the parallelogram, up to rounding of normalized coordinates.
        if not all(math.isclose(a + c, b + d, rel_tol=0, abs_tol=1e-12)
                   for a, b, c, d in zip(tl, tr, br, bl, strict=True)):
            raise ValueError("Non-affine axes corners")
        if not math.isfinite(self.determinant) or abs(self.determinant) <= math.ulp(1.0):
            raise ValueError("Degenerate axes box")

    @property
    def determinant(self):
        """Signed area of the transformed axes box as a fraction of the full image."""
        (x, y), (rx, ry), _, (bx, by) = self.corners
        return (rx - x) * (by - y) - (ry - y) * (bx - x)

    def temperature(self, x, y):
        """Invert the panel's affine transform at a predicted point, returning °C."""
        (x0, y0), _, _, (bx, by) = self.corners
        u = ((x - x0) * (by - y0) - (y - y0) * (bx - x0)) / self.determinant
        return self.xlim[0] + u * (self.xlim[1] - self.xlim[0]) - (273.15 if self.x_unit == "K" else 0)

    def enthalpy(self, area_frac):
        """Convert whole-image peak area to J/g. Offsets and signal polarity cancel."""
        span = abs((self.xlim[1] - self.xlim[0]) * (self.ylim[1] - self.ylim[0]))
        factor = self.y_factor * (self.mass_mg if self.per_mass else 1.0)
        return area_frac / abs(self.determinant) * span / (factor * (self.rate_K_per_min / 60))

    def type_id(self, is_step, visual_up):
        """Decode a shape and its visual direction using this panel's exothermic direction."""
        return 2 if is_step else int(bool(visual_up) == self.exo_up)


@dataclass(slots=True)
class Plot:
    """One image, even if it has no drawn events. All three event sequences use CSV order."""

    seed: int
    path: str
    width: int
    height: int
    targets: dict
    oracle: tuple
    truth: tuple
    digest: str | None


def _number(value):
    if value is None or value == "":
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite label value")
    return value


def _calibration(panel, line, boxes, width, height):
    name = line["axis"]
    axes = panel["geometry"]["axes"][name]
    units = panel["units"]
    corners = tuple((boxes[name, k][0] / width, 1 - boxes[name, k][1] / height) for k in CORNERS)
    return Oracle(corners, tuple(axes["xlim"]), tuple(axes["ylim"]), units["x"], units["y"],
                  units["per_mass"], units["y_factor"], line["mass_mg"], line["rate_K_per_min"],
                  units["exo_up"], line["direction"])


def includes_appearances(record):
    """Some archives with per-view rows predate the explicit table selector."""
    policy = record["image"].get("appearances")
    table = record["image"].get("table")
    if policy not in (None, APPEARANCE_POLICY) or table not in (None, "all", "measured"):
        raise ValueError(f"Unknown appearance policy or table: {policy!r}, {table!r}")
    if not policy:
        if table == "all" or any(p.get("appearances") for p in [record, *record.get("panels", ())]):
            raise ValueError(f"{record['path']}: missing appearance policy")
        return False
    return table != "measured"


def events(record):
    """Follow the table order within each panel, with distinct identities for repeated views."""
    include = includes_appearances(record)
    for panel in [record, *record.get("panels", [])]:
        boxes = {(p["axis"], p["name"].split("_")[1]): (p["x"], p["y"])
                 for p in panel["points"] if p["name"].startswith("box_")}
        extra = panel.get("appearances", ()) if include else ()
        if extra:
            ids = [(c["panel"], c["index"]) for c in [*panel["curves"], *extra]]
            if (len(ids) != len(set(ids))
                    or any(c["index"] < panel["n_curves"] for c in extra)):
                raise ValueError(f"{record['path']}: invalid appearance labels")
        for curve in [*panel["curves"], *extra]:
            for line in [curve, *curve["branches"]]:
                if (curve["index"] < panel.get("n_curves", len(panel["curves"]))
                        and not panel["geometry"]["axes"][line["axis"]]["rows"]):
                    continue
                calibration = _calibration(panel, line, boxes, record["image"]["W"], record["image"]["H"])
                for event in line["events"]:
                    if event["drawn"]:
                        yield line, event, boxes, calibration


def _check_row(record, row, line, event, boxes, oracle):
    ids = ("panel", "curve", "branch", "event_number", "event_index")
    key = (line["panel"], line["index"], line["branch"], event["event_number"], event["index"])
    if (int(row["seed"]) != record["seed"] or row["path"] != record["path"]
            or tuple(int(row[k]) for k in ids) != key or row["event"] != event["type"]
            or row["axis"] != line["axis"] or int(row["event_sign"]) != event["sign"]):
        raise ValueError(f"{record['path']}: inconsistent event identity {key}")
    expected = dict(img_W=record["image"]["W"], img_H=record["image"]["H"],
                    mass_mg=oracle.mass_mg, rate_K_per_min=oracle.rate_K_per_min,
                    xlim0=oracle.xlim[0], xlim1=oracle.xlim[1], ylim0=oracle.ylim[0], ylim1=oracle.ylim[1])
    for k in CORNERS:
        expected[f"box_{k}_x"], expected[f"box_{k}_y"] = boxes[line["axis"], k]
    if (any(_number(row[k]) != v for k, v in expected.items()) or row["x_unit"] != oracle.x_unit
            or row["y_unit"] != oracle.y_unit or row["direction"] != oracle.direction
            or row["convention"] != ("exo_up" if oracle.exo_up else "exo_down")):
        raise ValueError(f"{record['path']}: inconsistent calibration for {key}")
    if any(_number(row[k]) != event["truth"][k] for k in ("peak_C", "tg_C", "dH")):
        raise ValueError(f"{record['path']}: inconsistent event truth for {key}")
    return dict(zip(ids, key))


def _areas(row, ref, oracle, allow_missing):
    """Read the three exported areas as one unit. Never derive a training target from enthalpy."""
    if allow_missing and not any(k in row or k in ref for k in AREA_FIELDS):
        return dict.fromkeys(AREA_FIELDS)
    if not all(k in row and k in ref for k in AREA_FIELDS):
        raise ValueError(f"{row['path']}: missing generator area fields")
    values = {k: _number(row[k]) for k in AREA_FIELDS}
    step = row["event"] == "glass_transition"
    if any(v != ref[k] or (v is None) != step or (v is not None and v < 0) for k, v in values.items()):
        raise ValueError(f"{row['path']}: inconsistent peak area")
    if not step:
        pixels = values["area_px2"] / (int(row["img_W"]) * int(row["img_H"]))
        axes = values["area_axes_frac"] * abs(oracle.determinant)
        # Computing the determinant after normalization can round the last few digits.
        if not all(math.isclose(f, values["area_frac"], rel_tol=1e-10) for f in (pixels, axes)):
            raise ValueError(f"{row['path']}: inconsistent area scales")
    return values


def _flag(value):
    if value in ("", None):
        return None
    if value in (True, "True", "1"):
        return True
    if value in (False, "False", "0"):
        return False
    raise ValueError(f"Invalid point flag {value!r}")


def _point(row, points, name, width, height):
    """Keep unknown coordinates distinct from the top-left corner and from cropped points."""
    ref = points[name] or {}
    x, y = (_number(row[f"{name}_{axis}"]) for axis in ("x", "y"))
    known = ref.get("xy_px") is not None
    if ((x, y) != (tuple(ref["xy_px"]) if known else (None, None))
            or _number(row[name + "_C"]) != ref.get("temperature_C")):
        raise ValueError(f"{row['path']}: inconsistent {name} coordinates")
    flags = tuple(_flag(row[f"{name}_{k}"]) for k in FLAGS)
    if flags != tuple(ref.get(k) for k in FLAGS):
        raise ValueError(f"{row['path']}: inconsistent {name} flags")
    if known and (flags[0] != (0 <= x < width and 0 <= y < height) or None in flags):
        raise ValueError(f"{row['path']}: invalid {name} flags")
    xy = (x / width, 1 - y / height) if known else (0.0, 0.0)
    return xy, (known, *flags)


def _visibility(row, ref, name, labelled, uniform, blocks):
    """Keep earlier datasets readable, but never silently accept partial visibility labels."""
    ref = ref or {}
    keys = ("hidden",) if blocks else ("hidden", "occluded")
    values = tuple(_flag(row.get(f"{name}_{key}")) for key in keys)
    if not labelled:
        if any(v is not None for v in values):
            raise ValueError(f"{row['path']}: missing {name} visibility in JSON")
        return False, False
    if (any(f"{name}_{key}" not in row for key in keys)
            or ref and not all(key in ref for key in keys)
            or blocks and ("occluded" in ref or f"{name}_occluded" in row)
            or values != tuple(ref.get(k) for k in keys)):
        raise ValueError(f"{row['path']}: inconsistent {name} visibility")
    hidden = values[0]
    occluded = ref.get("occluded")
    if ref:
        on_plot = (not uniform and ref.get("inside_image") and ref.get("inside_box")
                   and ref.get("in_recording") and not ref.get("in_break"))
        if (hidden is None or not hidden and not on_plot
                or not blocks and hidden == bool(on_plot and occluded is False)):
            raise ValueError(f"{row['path']}: invalid {name} visibility")
    return bool(hidden), bool(occluded)


def _targets(n, *, blocks=False):
    """Finite placeholders are accompanied by masks. Flag columns are anchor, a, b."""
    out = {k: np.zeros(n, dtype=np.float32)
           for k in ("present", "ignored", "boundary_valid", "area_valid", "visual_up", "is_step")}
    out.update({k: np.zeros(n) for k in ("event_frac", "point_y", "area_frac", "log_area")})
    keys = ("known", "inside_image", "hidden") if blocks else ("known", *FLAGS, "hidden", "occluded")
    out.update({k: np.zeros((n, 3), dtype=bool) for k in keys})
    if blocks:
        out["endpoint_valid"] = np.zeros((n, 2), dtype=bool)
    out["visibility_known"] = np.zeros(n, dtype=bool)
    return dict(out, drawn=np.ones(n, dtype=bool), boundaries=np.zeros((n, 2, 2)), curve=np.zeros(n, dtype=np.int64))


def make_plot(record, rows, *, allow_missing_area=False):
    """Convert one plots.jsonl record and its label rows, either typed or read from CSV."""
    width, height = record["image"]["W"], record["image"]["H"]
    if width <= 0 or height <= 0:
        raise ValueError(f"{record['path']}: invalid final image size")
    rows = list(rows)
    policy = record["image"].get("visibility")
    if policy not in (None, VISIBILITY_POLICY):
        raise ValueError(f"Unknown visibility policy {policy!r}")
    blocks = policy == VISIBILITY_POLICY
    targets = _targets(len(rows), blocks=blocks)
    truth, oracles, groups = [], [], {}
    for i, (row, info) in enumerate(zip(rows, events(record), strict=True)):
        line, event, boxes, oracle = info
        ids = _check_row(record, row, line, event, boxes, oracle)
        oracles.append(oracle)
        key = ids["panel"], ids["curve"]
        targets["curve"][i] = groups.setdefault(key, len(groups))
        step = event["type"] == "glass_transition"
        targets["is_step"][i] = step
        targets["visual_up"][i] = (event["sign"] > 0) == oracle.exo_up

        ref = event["reference"]
        areas = _areas(row, ref, oracle, allow_missing_area)
        area = areas["area_frac"]
        if area is not None and area > 0:
            targets["area_valid"][i] = 1
            targets["area_frac"][i] = area
            targets["log_area"][i] = math.log10(area)

        names = ("tg" if step else "peak", "start", "end")
        labelled = blocks or any("hidden" in p or "occluded" in p for p in ref["points"].values() if p)
        targets["visibility_known"][i] = labelled
        for j, name in enumerate(names):
            xy, flags = _point(row, ref["points"], name, width, height)
            hidden, occluded = _visibility(row, ref["points"][name], name, labelled,
                                           record["image"].get("uniform"), blocks)
            targets["hidden"][i, j] = hidden
            if not blocks:
                targets["occluded"][i, j] = occluded
            if j == 0:
                targets["event_frac"][i], targets["point_y"][i] = xy
            else:
                targets["boundaries"][i, j - 1] = xy
            for k, flag in zip(("known", *FLAGS), flags):
                if k in targets:
                    targets[k][i, j] = bool(flag)
        available = targets["known"][i] & targets["inside_image"][i]
        targets["ignored"][i] = available[0] and targets["hidden"][i, 0]
        visible = available & ~targets["hidden"][i]
        targets["present"][i] = visible[0]
        if blocks:
            targets["endpoint_valid"][i] = visible[0] & visible[1:]
            pair = visible.all()
        else:
            pair = visible[1:].all() and not targets["hidden"][i, 0]
        targets["boundary_valid"][i] = pair
        if labelled and not pair:
            targets["area_valid"][i] = 0
        truth.append(dict(ids, axis=line["axis"], event=event["type"], type_id=TYPES.index(event["type"]),
                          start_C=_number(row["start_C"]), end_C=_number(row["end_C"]),
                          **event["truth"], **areas))
    if targets["visibility_known"].any() and not targets["visibility_known"].all():
        raise ValueError(f"{record['path']}: partially labelled visibility")
    return Plot(record["seed"], record["path"], width, height, targets, tuple(oracles), tuple(truth),
                record["image"].get("sha256"))


def check_original(folder, record):
    """Verify an archived full-size image against dscgen's original bytes."""
    path = Path(folder) / record["path"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record["image"]["sha256"]:
            raise ValueError(f"Wrong image digest for {path}")


def iter_plots(folder, *, allow_missing_area=False, verify_originals=False):
    """Join by increasing seed in bounded memory, including empty records and gaps from failed seeds.

    Set allow_missing_area only to inspect a pre-area dataset. Its area targets are masked.
    """
    folder = Path(folder)
    with (folder / "plots.jsonl").open(encoding="utf-8") as plots, \
            (folder / "labels.csv").open(encoding="utf-8", newline="") as labels:
        csv_rows = csv.DictReader(labels)
        names = set(csv_rows.fieldnames or ())
        if not names.issuperset(AREA_FIELDS) and (not allow_missing_area or names.intersection(AREA_FIELDS)):
            raise ValueError(f"{folder}: missing generator area fields")
        grouped = groupby(csv_rows, lambda row: int(row["seed"]))
        row_seed, rows = next(grouped, (None, ()))
        previous = -1
        for record in map(json.loads, plots):
            if verify_originals:
                check_original(folder, record)
            seed = record["seed"]
            if seed <= previous or (row_seed is not None and row_seed < seed):
                raise ValueError(f"{folder}: inconsistent seed order at {seed}")
            previous = seed
            if row_seed == seed:
                yield make_plot(record, rows, allow_missing_area=allow_missing_area)
                row_seed, rows = next(grouped, (None, ()))
            else:
                yield make_plot(record, (), allow_missing_area=allow_missing_area)
        if row_seed is not None:
            raise ValueError(f"{folder}: extra label rows for seed {row_seed}")


def pad_targets(plots):
    """Pad only a batch, with one masked slot for an all-empty batch. No oracle or truth fields."""
    n = max(1, max(len(p.truth) for p in plots))
    result = {}
    for k, values in plots[0].targets.items():
        dtype = np.float32 if values.dtype.kind == "f" else values.dtype
        result[k] = np.zeros((len(plots), n, *values.shape[1:]), dtype=dtype)
        for i, p in enumerate(plots):
            result[k][i, :len(p.truth)] = p.targets[k]
    return result
