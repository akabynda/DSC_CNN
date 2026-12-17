"""Reproduce the geometry experiment report from saved test predictions and a dataset audit."""
import argparse
import csv
import json
import os
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from .common import DATA, ROOT, boundary_error
from .corpus import GeometrySet
from .geometry_metrics import CELL_LIMIT, evaluate
from .geometry_reader import calibrate, ignored_predictions
from .geometry_train import atomic, write_json
from .models import TAG_SIZE

RATES = {
    "f1": ("matched", "present", "predicted"),
    "precision": ("matched", "predicted"),
    "recall": ("matched", "present"),
    "boundary_pass": ("boundary_correct", "boundaries"),
    "dH_pass": ("dH_correct", "areas"),
    "center_pass": ("center_correct", "present"),
    "type": ("type_correct", "present"),
}


def pooled(rows):
    """Pool event counts, keeping empty images in plot counts and false detections."""
    counts = Counter()
    for row in rows:
        counts.update({k: row[k] for k in ("plots", "present", "matched", "predicted", "areas", "boundaries",
                                          "boundary_correct", "dH_correct", "center_correct", "type_correct")})
    out = dict(counts)
    for key, (numerator, *denoms) in RATES.items():
        total = sum(counts[d] for d in denoms)
        out[key] = len(denoms) * counts[numerator] / total if total else (0.0 if key == "f1" else None)
    return out


def intervals(rows, *, resamples=2000, seed=0, baseline=None):
    """Percentile intervals. Each resampled seed carries its entire plot and all its events."""
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(rows), size=(resamples, len(rows)), dtype=np.int32)
    keys = {k for cols in RATES.values() for k in cols}

    def totals(items):
        return {k: np.array([row[k] for row in items])[sample].sum(axis=1) for k in keys}

    def rate(sums, numerator, denoms):
        total = sum(sums[d] for d in denoms)
        if len(denoms) == 2:
            total = np.maximum(1, total)
        values = np.full(resamples, np.nan)
        np.divide(len(denoms) * sums[numerator], total, out=values, where=total > 0)
        return values

    sums = totals(rows)
    if baseline is not None:
        if len(baseline) != len(rows):
            raise ValueError("Paired intervals require equal plot counts")
        previous = totals(baseline)
    result = {}
    for key, (numerator, *denoms) in RATES.items():
        values = rate(sums, numerator, denoms)
        if baseline is not None:
            values -= rate(previous, numerator, denoms)
        values = values[np.isfinite(values)]
        result[key] = np.quantile(values, [.025, .975]).tolist() if len(values) else None
    return result


def from_prediction(row, plot, threshold):
    """Restore array ranks and float32 rounding, including an empty detector output."""
    if (row["seed"], row["digest"], row["path"], row["threshold"]) != (plot.seed, plot.digest, plot.path, threshold):
        raise ValueError(f"Different prediction inputs for {plot.seed}")
    fields = {k: np.asarray(v, dtype=np.float32) for k, v in row["predictions"].items()}
    fields["boundaries"] = fields["boundaries"].reshape(-1, 2, 2)
    fields["tag"] = fields["tag"].reshape(-1, TAG_SIZE)
    if any(len(v) != len(fields["score"]) for v in fields.values()) or (fields["score"] < threshold).any():
        raise ValueError(f"Invalid prediction rows for {plot.seed}")
    return fields


def points(t, i, valid=True):
    """Overlay positions in full image fractions, origin at the top left."""
    xy = [[t["event_frac"][i], 1 - t["point_y"][i]]]
    if valid:
        xy.extend([[x, 1 - y] for x, y in t["boundaries"][i]])
    return np.round(np.array(xy, dtype=float), 6).tolist()


def overlay(plot, pred):
    t = plot.targets
    anchors = np.flatnonzero(t["present"])
    ground = {i: points(t, i, t["boundary_valid"][i]) for i in anchors}
    matched, extra, details, skipped, hidden = [], [], [], [], []
    if "hidden" in t:
        for i, index in np.argwhere(t["hidden"] & t["inside_image"] & t["known"]):
            p = points(t, i)[index]
            hidden.append([*p, int(index != 0), bool(t["occluded"][i, index])])
    totals = [int(((t["is_step"][anchors] == step) & (t["boundary_valid"][anchors] > 0)).sum())
              for step in (0, 1)]
    answers = calibrate([plot], pred)
    ignore = ignored_predictions(plot, pred, answers)
    for j, reading in enumerate(answers):
        detection = points(pred, j)
        if ignore[j]:
            skipped.append(detection[0])
        elif reading is None:
            extra.append(detection)
        else:
            i = reading["event_row"]
            matched.append([ground.pop(i), detection])
            # Use unrounded coordinates. View coordinates are for display only.
            error = (float(boundary_error(t["boundaries"][i], pred["boundaries"][j]))
                     if t["boundary_valid"][i] else None)
            details.append([int(t["is_step"][i]), error])
    return dict(matched=matched, missed=list(ground.values()), extra=extra, details=details, pair_totals=totals,
                hidden=hidden, skipped=skipped)


def pair_diagnostics(views, scores):
    """Partition evaluable pairs by reference type and the first unsuccessful step."""
    groups = {}
    for step, name in enumerate(("peak", "tg")):
        total = sum(v["pair_totals"][step] for v in views)
        errors = [e for v in views for kind, e in v["details"] if kind == step and e is not None]
        correct = sum(int(e <= CELL_LIMIT) for e in errors)
        groups[name] = dict(total=total, missed=total - len(errors), outside=len(errors) - correct, correct=correct)
    if (sum(v["total"] for v in groups.values()) != scores["boundaries"]
            or sum(v["correct"] for v in groups.values()) != scores["boundary_correct"]
            or sum(v["correct"] + v["outside"] for v in groups.values()) != scores["boundary_measured"]):
        raise ValueError("Inconsistent boundary diagnostics")
    return groups


def update_count(run, config):
    """The mixed-precision scaler can skip a gradient update. Report actual optimizer steps."""
    if not (run / "last.pt").is_file():
        return None
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    steps = state["scheduler"]["last_epoch"]
    actual = {int(v["step"]) for v in state["optimizer"]["state"].values()}
    if (state["config"] != config or state["epoch"] != config["epochs"] or actual != {steps}
            or not 0 <= steps <= config["steps"]):
        raise ValueError("Inconsistent training checkpoint")
    return steps


def strata(keys, events, panels, warned):
    n = len(keys)
    return ("0–7" if n < 8 else "8–15" if n < 16 else "16–24",
            "0" if not events else "1–8" if events <= 8 else "9–24" if events <= 24 else
            "25–48" if events <= 48 else "49+",
            "Несколько панелей" if panels > 1 else "Одна панель",
            "Без чисел по Y" if "y-numbers" in keys else "Без мутации y-numbers",
            "Есть предупреждения" if warned else "Без предупреждений")


def check_metrics(measured, saved):
    for key, value in measured.items():
        if key in ("ignored_anchors", "ignored_predictions") and key not in saved and value == 0:
            continue
        if value != saved[key]:
            raise ValueError(f"Metric differs after reading saved predictions: {key}")


def analyze_test(test, run, out, config, result, *, per_plot=None, strict=False):
    if test.fingerprint != result["test_fingerprint"]:
        raise ValueError("Wrong test split")
    threshold = result["threshold"]
    rows, views, groups, predictions = [], [], {}, []
    all_plots = test.plots()
    with (run / "predictions.jsonl").open(encoding="utf-8") as file:
        records = iter(map(json.loads, file))
        plots = iter(all_plots)
        for part in test.parts:
            with (part / "plots.jsonl").open(encoding="utf-8") as meta:
                for rec in map(json.loads, meta):
                    plot = next(plots)
                    pred = from_prediction(next(records), plot, threshold)
                    predictions.append(pred)
                    score = evaluate([plot], [pred], threshold, config["area_baseline"])
                    rows.append(score)
                    if per_plot is not None:
                        per_plot[plot.seed] = score
                    n, panels = len(rec["selected_extra"]), 1 + len(rec.get("panels", ()))
                    warned = bool(rec.get("layout_warnings"))
                    for group in strata(rec["selected_extra"], score["present"], panels, warned):
                        groups.setdefault(group, []).append(score)
                    relpath = Path(os.path.relpath(part / plot.path, out)).as_posix()
                    views.append(dict(seed=plot.seed, path=relpath, n=n, panels=panels,
                                      keys=rec["selected_extra"], warned=warned,
                                      **overlay(plot, pred)))
        if next(plots, None) is not None or next(records, None) is not None:
            raise ValueError("Unexpected plots or predictions")
    measured = evaluate(all_plots, predictions, threshold, config["area_baseline"])
    check_metrics(measured, result["geometry"])
    analysis = dict(groups={k: pooled(v) for k, v in groups.items()}, intervals=intervals(rows),
                    boundary_groups=pair_diagnostics(views, measured), cell_limit=float(CELL_LIMIT))
    if strict or config.get("map_scale", 1) == 2:
        native = evaluate(all_plots, predictions, threshold, config["area_baseline"], map_scale=2)
        if config.get("map_scale", 1) == 2 and native != result["native_geometry"]:
            raise ValueError("Inconsistent native grid metrics")
        analysis["strict_geometry"] = native
    if (sum(len(v["extra"]) + len(v["matched"]) for v in views) != measured["predicted"]
            or sum(len(v["skipped"]) for v in views) != measured["ignored_predictions"]):
        raise ValueError("Inconsistent display masks")
    return analysis, views


def history(run):
    with (run / "log.csv").open(newline="", encoding="utf-8") as f:
        return [{key: float(r[key]) for key in ("epoch", "seconds", "loss", "val_loss", "f1", "boundary_pass",
                                                "dH_pass", "threshold")} for r in csv.DictReader(f)]


def build(run, out):
    config = json.loads((run / "config.json").read_bytes())
    result = json.loads((run / "test.json").read_bytes())
    audit = json.loads((out / "dataset.json").read_bytes())
    log = history(run)
    for name in ("train", "val", "test"):
        expected = (config if name != "test" else result)[name + "_fingerprint"]
        if audit["splits"][name]["fingerprint"] != expected:
            raise ValueError(f"Wrong audit for {name}")
    with closing(GeometrySet(DATA / config["data"] / "test")) as test:
        analysis, views = analyze_test(test, run, out, config, result)
    summary = dict(config=config, audit=audit["splits"], log=log, result=result,
                   updates=update_count(run, config), **analysis)
    write_json(out / "report.json", summary)
    write_page(out, dict(**summary, views=views))


def write_page(out, contents):
    template = (Path(__file__).parent / "templates/geometry_report.html").read_text(encoding="utf-8")
    body = json.dumps(contents, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with atomic(out / "index.html") as f:
        f.write(template.replace("/*REPORT*/null", body.replace("<", "\\u003c")))
    print(out / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    build(ROOT / "runs" / args.name, ROOT / "reports" / args.name)
