"""Verify dscgen outputs and build a point table and offline visual review for the pilot."""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

from PIL import Image

from .common import MAP_H, MAP_W

HERE = Path(__file__).resolve().parent


def project(row, temperature, level):
    """Interpolate along the panel's two transformed axes, including rotation and stretch."""
    x = temperature + (273.15 if row["x_unit"] == "K" else 0)
    u = (x - float(row["xlim0"])) / (float(row["xlim1"]) - float(row["xlim0"]))
    v = (float(row["ylim1"]) - level) / (float(row["ylim1"]) - float(row["ylim0"]))
    xy = []
    for axis in ("x", "y"):
        a, b, c = (float(row[f"box_{corner}_{axis}"]) for corner in ("tl", "tr", "bl"))
        xy.append(a + u * (b - a) + v * (c - a))
    return xy


def boundary_pair(row, reference, width, height):
    """Keep both final-image coordinates together. The slots have no directional meaning."""
    pair = {}
    error = 0.0
    for slot, source in (("a", "start"), ("b", "end")):
        ref = reference[source]
        if not ref or not ref["xy_px"] or not row[source + "_x"] or not row[source + "_y"]:
            raise ValueError(f"{row['path']}: missing {source} coordinates")
        x, y = float(row[source + "_x"]), float(row[source + "_y"])
        temp = float(row[source + "_C"])
        inside = 0 <= x < width and 0 <= y < height
        covered = bool(int(row[source + "_covered"]))
        in_box = row[source + "_inside_box"] == "True"
        if ([x, y] != ref["xy_px"] or temp != ref["temperature_C"] or covered != ref["covered"]
                or inside != ref["inside_image"] or inside != (row[source + "_inside_image"] == "True")
                or in_box != ref["inside_box"]):
            raise ValueError(f"{row['path']}: {source} differs from plots.jsonl")
        residual = math.dist([x, y], project(row, temp, ref["plot_xy"][1]))
        if not math.isfinite(residual) or residual > 1e-6:
            raise ValueError(f"{row['path']}: projected {source} differs by {residual} px")
        error = max(error, residual)
        values = dict(x=x, y=y, x_frac=x / width, y_frac_bottom=1 - y / height,
                      temperature_C=temp, covered=covered, inside=inside, inside_box=in_box)
        pair.update({f"{slot}_{name}": value for name, value in values.items()})
    return pair, error


def point(row, event, width, height):
    """A peak or Tg anchor and its unordered pair of boundaries."""
    kind = "tg" if row["event"] == "glass_transition" else "peak"
    x, y = float(row[kind + "_x"]), float(row[kind + "_y"])
    temp = float(row[kind + "_C"])
    reference = event["reference"]["points"]
    if [x, y] != reference[kind]["xy_px"]:
        raise ValueError(f"{row['path']}: point differs from plots.jsonl")
    residual = math.dist([x, y], project(row, temp, float(row["event_y"])))
    onset = None
    if kind == "peak":
        onset = [float(row["onset_x"]), float(row["onset_y"])]
        if onset != reference["onset"]["xy_px"]:
            raise ValueError(f"{row['path']}: onset differs from plots.jsonl")
        level = reference["onset"]["plot_xy"][1]
        residual = max(residual, math.dist(onset, project(row, float(row["onset_C"]), level)))
    # dscgen uses 1e-6 px for numerical error on the edges of an axes box.
    if not math.isfinite(residual) or residual > 1e-6:
        raise ValueError(f"{row['path']}: projected point differs by {residual} px")
    inside = 0 <= x < width and 0 <= y < height
    if inside != (row[kind + "_inside_image"] == "True"):
        raise ValueError(f"{row['path']}: inconsistent image bounds")
    pair, pair_error = boundary_pair(row, reference, width, height)
    return dict(panel=int(row["panel"]), curve=int(row["curve"]), branch=int(row["branch"]),
                event_number=int(row["event_number"]), event=row["event"], mass_mg=float(row["mass_mg"]),
                units=row["units"], x=x, y=y, x_frac=x / width, y_frac_bottom=1 - y / height,
                temperature_C=temp, dH=float(row["dH"]) if kind == "peak" else None,
                covered=bool(int(row[kind + "_covered"])), inside=inside, error_px=max(residual, pair_error),
                **pair)


def map_cell(p, width, height):
    """Zero-based column and row for a center on the final raster."""
    return int(p["x"] / width * MAP_W), int(p["y"] / height * MAP_H)


def events(panels):
    for panel in panels:
        for curve in panel["curves"]:
            for line in [curve, *curve["branches"]]:
                if panel["geometry"]["axes"][line["axis"]]["rows"]:
                    for event in line["events"]:
                        if event["drawn"]:
                            yield line, event


def check_image(folder, rec, rows):
    path = folder / rec["path"]
    image = rec["image"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != image["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    with Image.open(path) as im:
        im.load()
        w, h = im.size
        if (w, h) != (image["W"], image["H"]):
            raise ValueError(f"{path}: image dimensions differ")
    panels = [rec, *rec.get("panels", [])]
    points = []
    for line, ev in events(panels):
        row = next(rows, None)
        if not row or (int(row["seed"]), row["path"]) != (rec["seed"], rec["path"]):
            raise ValueError(f"{path}: missing or out-of-order CSV row")
        key = tuple(int(row[k]) for k in ("panel", "curve", "branch", "event_number", "event_index"))
        if key != (line["panel"], line["index"], line["branch"], ev["event_number"], ev["index"]):
            raise ValueError(f"{path}: incorrect event identifier {key}")
        if (row["event"] != ev["type"] or float(row["mass_mg"]) != line["mass_mg"]
                or (int(row["img_W"]), int(row["img_H"])) != (w, h)
                or int(row["layout_warning"]) != bool(rec["layout_warnings"])):
            raise ValueError(f"{path}: inconsistent event metadata")
        for name in ("peak_C", "tg_C", "dH", "onset_C"):
            if (float(row[name]) if row[name] else None) != ev["truth"][name]:
                raise ValueError(f"{path}: inconsistent value for {name}")
        points.append(point(row, ev, w, h))
    keys = sorted({key for p in panels for key in p["applied_keys"]})
    rotation = rec["mutators"].get("rotation", {})
    angle = 0
    if rotation.get("applied"):
        angle = rotation["angle"][0] * (1 if rotation["direction"][0] == "counterclockwise" else -1)
    cells = Counter(map_cell(p, w, h) for p in points if p["inside"])
    for p in points:
        p["collision"] = p["inside"] and cells[map_cell(p, w, h)] > 1
    multi_mass = any(len({c["mass_mg"] for c in p["curves"]}) > 1 for p in panels)
    mw_mass = any(p["units"]["y"] == "mW" and len({c["mass_mg"] for c in p["curves"]}) > 1 for p in panels)
    return dict(seed=rec["seed"], path=rec["path"], w=w, h=h, panels=len(panels), points=points,
                curves=sum(len(p["curves"]) for p in panels), angle=angle, multi_mass=multi_mass,
                mw_mass=mw_mass, keys=keys, warnings=[w["code"] for w in rec["layout_warnings"]],
                collisions=sum(count > 1 for count in cells.values()))


def read_part(folder):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    with (folder / "failed.csv").open(encoding="utf-8", newline="") as src:
        failed = [int(r["seed"]) for r in csv.DictReader(src)]
    with (folder / "labels.csv").open(encoding="utf-8", newline="") as src, \
            (folder / "plots.jsonl").open(encoding="utf-8") as plots:
        rows = csv.DictReader(src)
        items = [check_image(folder, json.loads(line), rows) for line in plots]
        if next(rows, None) is not None:
            raise ValueError(f"{folder}: extra labels")
    seeds = [i["seed"] for i in items]
    expected = range(run["first_seed"], run["first_seed"] + run["n"])
    if (sorted(seeds + failed) != list(expected) or len(seeds) != run["written"] or len(failed) != run["failed"]
            or sum(bool(i["warnings"]) for i in items) != run["warned"]):
        raise ValueError(f"{folder}: inconsistent run counts or seeds")
    return items, failed


def summarize(items, failed):
    points = [p for i in items for p in i["points"]]
    return dict(images=len(items), failed_seeds=failed, events=len(points),
                event_types=Counter(p["event"] for p in points),
                panels=Counter(i["panels"] for i in items), rotated=sum(bool(i["angle"]) for i in items),
                different_masses=sum(i["multi_mass"] for i in items), different_masses_mW=sum(i["mw_mass"] for i in items),
                layout_warnings=sum(bool(i["warnings"]) for i in items),
                warning_counts=Counter(code for i in items for code in i["warnings"]),
                covered_points=sum(p["covered"] for p in points), outside_points=sum(not p["inside"] for p in points),
                boundary_points=2 * len(points),
                covered_boundaries=sum(p[s + "_covered"] for p in points for s in ("a", "b")),
                pairs_with_cover=sum(p["a_covered"] or p["b_covered"] for p in points),
                boundaries_outside_image=sum(not p[s + "_inside"] for p in points for s in ("a", "b")),
                boundaries_outside_box=sum(not p[s + "_inside_box"] for p in points for s in ("a", "b")),
                images_with_collisions=sum(bool(i["collisions"]) for i in items),
                max_error_px=max((p["error_px"] for p in points), default=0),
                applied_per_image=Counter(k for i in items for k in i["keys"]))


def build(folder, expected):
    items, failed = [], []
    for part in [folder, *sorted(folder.glob("extra-*"))]:
        images, skipped = read_part(part)
        for image in images:
            image["path"] = (part / image["path"]).relative_to(folder).as_posix()
        items.extend(images)
        failed.extend(skipped)
    seeds = [i["seed"] for i in items] + failed
    files = {f.relative_to(folder).as_posix() for ext in ("*.png", "*.jpg") for f in folder.rglob(ext)}
    if len(items) != expected or len(set(seeds)) != len(seeds) or files != {i["path"] for i in items}:
        raise ValueError(f"Expected {expected} unique images, found {len(items)} records and {len(files)} files")
    report = summarize(items, failed)
    template = (HERE / "templates" / "review.html").read_text(encoding="utf-8")
    data = json.dumps(items, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    with (folder / "points.csv.tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for i in items:
            for p in i["points"]:
                row = dict(seed=i["seed"], path=i["path"], img_W=i["w"], img_H=i["h"],
                           layout_warning=bool(i["warnings"]), **p)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
    (folder / "inspection.json.tmp").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (folder / "review.html.tmp").write_text(template.replace("/*DATA*/[]", data), encoding="utf-8")
    for name in ("points.csv", "inspection.json", "review.html"):
        os.replace(folder / (name + ".tmp"), folder / name)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected", type=int, default=1000)
    args = parser.parse_args()
    build(args.folder, args.expected)
