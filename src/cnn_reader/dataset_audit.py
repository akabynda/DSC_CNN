"""Verify split isolation, RGB caches, sampling, masks and ideal physical conversions."""
import argparse
import hashlib
import json
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from .common import MAP_H, MAP_W, rgb_pixels
from .corpus import IMAGE_SHAPE, GeometrySet
from .geometry import includes_appearances
from .geometry_reader import audit
from .synthesis import FIXED, save_json, selection


def density(x, y, scale=1):
    """Count excess anchors and unique occupied cells touching another occupied cell."""
    w, h = MAP_W * scale, MAP_H * scale
    col = np.clip((x.astype(np.float32) * w).astype(int), 0, w - 1)
    row = np.clip(((1 - y.astype(np.float32)) * h).astype(int), 0, h - 1)
    cells = set(zip(col.tolist(), row.tolist()))
    crowded = sum(any((c + dx, r + dy) in cells for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      if dx or dy) for c, r in cells)
    return len(x) - len(cells), crowded


def visibility_stats(t, counts):
    """Audit the original and masked populations separately, including hidden in-frame coordinates."""
    in_frame = t["known"] & t["inside_image"]
    counts["original_anchors"] += int(in_frame[:, 0].sum())
    counts["original_pairs"] += int(in_frame.all(axis=1).sum())
    if "visibility_known" not in t or not t["visibility_known"].any():
        return
    if not t["visibility_known"].all():
        raise ValueError("Mixed visibility formats in a shard")
    hidden = t["hidden"]
    visible = in_frame & ~hidden
    active = visible[:, 0]
    legacy = "occluded" in t
    endpoints = active[:, None] & visible[:, 1:]
    paired = endpoints.all(axis=1)
    masked = in_frame[:, 0] & hidden[:, 0]
    valid_area = paired & (t["area_frac"] > 0) & (t["is_step"] == 0)
    if (not np.array_equal(t["present"], active) or not np.array_equal(t["ignored"], masked)
            or not np.array_equal(t["boundary_valid"], paired) or not np.array_equal(t["area_valid"], valid_area)
            or legacy and np.any(t["occluded"] & ~hidden)
            or not legacy and ("endpoint_valid" not in t or not np.array_equal(t["endpoint_valid"], endpoints))):
        raise ValueError("Cached supervision disagrees with visibility flags")
    counts["visibility_labels"] += len(active)
    counts["ignored_anchors"] += int(masked.sum())
    counts["hidden_endpoints"] += int((in_frame[:, 1:] & hidden[:, 1:]).sum())
    if legacy:
        counts["occluded_anchors"] += int((in_frame[:, 0] & t["occluded"][:, 0]).sum())
        counts["occluded_endpoints"] += int((in_frame[:, 1:] & t["occluded"][:, 1:]).sum())
        counts["visible_under_cover"] += int((active & t["covered"][:, 0]).sum())
    else:
        counts["single_boundaries"] += int((endpoints.sum(axis=1) == 1).sum())
    counts["lost_anchor_pairs"] += int((in_frame.all(axis=1) & ~active).sum())
    counts["lost_endpoint_pairs"] += int((in_frame.all(axis=1) & active & ~paired).sum())


def record_stats(record, counts, hist, plan):
    keys = record["selected_extra"]
    if set(record["applied_keys"]) != {*keys, *FIXED}:
        raise ValueError(f"Different requested and applied mutators at {record['seed']}")
    hist["extras"][len(keys)] += 1
    hist["mutators"].update(keys)
    counts["multi_panel"] += int(bool(record.get("panels")))
    counts["warned"] += int(bool(record.get("layout_warnings")))
    counts["no_y_numbers"] += int("y-numbers" in keys)
    counts["uniform"] += int(record["image"].get("uniform", False))
    include = includes_appearances(record)
    for panel in [record, *record.get("panels", [])]:
        counts["panels"] += 1
        lo, hi = plan["curves"]
        if not lo <= panel["n_curves"] <= hi or panel["n_curves"] != len(panel["curves"]):
            raise ValueError(f"Unexpected curve count at {record['seed']}")
        hist["curves_per_panel"][panel["n_curves"]] += 1
        extra = panel.get("appearances", ()) if include else ()
        for curve in [*panel["curves"], *extra]:
            appearance = curve["index"] >= panel["n_curves"]
            for line in [curve, *curve["branches"]]:
                lo, hi = plan["events"]
                if appearance:
                    lo = 1  # a copied view can contain only part of the original recording
                if not lo <= line["n_events"] <= hi or line["n_events"] != sum(e["drawn"] for e in line["events"]):
                    raise ValueError(f"Unexpected event count at {record['seed']}")
                if appearance:
                    counts["additional_events"] += line["n_events"]
                else:
                    hist["events_per_branch"][line["n_events"]] += 1
                if not appearance and not panel["geometry"]["axes"][line["axis"]]["rows"]:
                    continue
                for event in line["events"]:
                    if not event["drawn"]:
                        continue
                    points = event["reference"]["points"]
                    point = points["tg"] if event["type"] == "glass_transition" else points["peak"]
                    if point and point["inside_image"]:
                        counts["in_break"] += int(bool(point.get("in_break")))
                        counts["outside_box"] += int(not point["inside_box"])
                        counts["covered"] += int(bool(point["covered"]))


def check_split(folder, plan, seen):
    counts = Counter()
    hist = {k: Counter() for k in ("extras", "attempted_extras", "mutators", "attempted_mutators",
                                   "curves_per_panel", "events_per_branch", "failed_by")}
    temp_error = heat_error = 0.
    with closing(GeometrySet(folder)) as split:
        for part in split.parts:
            verify = audit(part)
            for k in ("plots", "empty_plots", "events", "anchors", "pairs", "areas"):
                counts[k] += verify[k]
            temp_error = max(temp_error, verify["max_temperature_error_K"])
            heat_error = max(heat_error, verify["max_enthalpy_error_J_g"] or 0)
            meta = json.loads((part / "shard.json").read_bytes())
            attempts = {}
            with (part / "failed.jsonl").open(encoding="utf-8") as file:
                for item in map(json.loads, file):
                    if item["seed"] in attempts:
                        raise ValueError(f"Repeated attempt at {item['seed']}")
                    attempts[item["seed"]] = item["keys"]
                    reason = item["error"].partition(":")[0].split()
                    hist["failed_by"][reason[0] if reason else "unknown"] += 1
                    counts["failed"] += 1
            failed = len(attempts)
            with (part / "plots.jsonl").open(encoding="utf-8") as file, zipfile.ZipFile(part / "rgb.zip") as archive:
                for rec in map(json.loads, file):
                    seed = rec["seed"]
                    if seed in attempts:
                        raise ValueError(f"Repeated attempt at {seed}")
                    attempts[seed] = rec["selected_extra"]
                    record_stats(rec, counts, hist, plan)
                    raw = archive.read(str(seed))
                    if len(raw) != np.prod(IMAGE_SHAPE):
                        raise ValueError(f"Invalid RGB shape at {seed}")
                    if folder.name == "test":
                        pixels = rgb_pixels(part / rec["path"], *IMAGE_SHAPE[:2], sha256=rec["image"]["sha256"])
                        if raw != pixels.tobytes():
                            raise ValueError(f"Test raster differs from original at {seed}")
                    for key in (seed, rec["image"]["sha256"], hashlib.sha256(raw).digest()):
                        if key in seen:
                            raise ValueError(f"Duplicate image or seed at {seed}")
                        seen.add(key)
            if (failed != meta["failed"] or len(attempts) - failed != meta["written"] or
                    sorted(attempts) != list(range(meta["first_seed"], meta["next_seed"]))):
                raise ValueError(f"Incomplete attempts at {part}")
            for seed, keys in attempts.items():
                if keys != selection(plan, seed):
                    raise ValueError(f"Unexpected draw for {seed}")
                hist["attempted_mutators"].update(keys)
                hist["attempted_extras"][len(keys)] += 1
            with np.load(part / "targets.npz", allow_pickle=False) as t:
                visibility_stats(t, counts)
                x, y = t["event_frac"], t["point_y"]
                present = t["present"] > 0
                counts["usable_areas"] += int((present & (t["area_valid"] > 0)).sum())
                if "covered" in t:
                    counts["covered_pairs"] += int((present & (t["boundary_valid"] > 0)
                                                     & t["covered"][:, 1:].any(axis=1)).sum())
                for start, end in zip(t["offsets"][:-1], t["offsets"][1:], strict=True):
                    on = present[start:end]
                    extra, near = density(x[start:end][on], y[start:end][on])
                    counts["cell_collisions"] += extra
                    counts["neighbor_cells"] += near
                    extra, near = density(x[start:end][on], y[start:end][on], 2)
                    counts["dense_collisions"] += extra
                    counts["dense_neighbor_cells"] += near
        return dict(**counts, histograms=hist, fingerprint=split.fingerprint,
                    max_temperature_error_K=temp_error if counts["events"] else None,
                    max_enthalpy_error_J_g=heat_error if counts["areas"] else None)


def check_dataset(folder):
    desc = json.loads((folder / "dataset.json").read_bytes())
    seen = set()
    results = {}
    for name in ("train", "val", "test"):
        row = check_split(folder / name, desc["plan"], seen)
        results[name] = row
        print(name, {k: v for k, v in row.items() if k != "histograms"}, flush=True)
    return dict(dataset=desc, splits=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check_dataset(args.folder)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_json(args.output, result)
