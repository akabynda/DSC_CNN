"""Reproduce the geometry experiment report from saved test predictions and a dataset audit."""
import argparse
import csv
import json
from collections import Counter
from contextlib import closing

import numpy as np
import torch

from .common import DATA, ROOT
from .corpus import GeometrySet
from .geometry_metrics import CELL_LIMIT, evaluate
from .geometry_train import write_json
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


def _rates(rows):
    n = sum("single_boundaries" in row for row in rows)
    if not n:
        return RATES
    if n != len(rows):
        raise ValueError("Mixed boundary metric schemas")
    return dict(RATES, single_boundary_pass=("single_boundary_correct", "single_boundaries"))


def pooled(rows):
    """Pool event counts, keeping empty images in plot counts and false detections."""
    rows = list(rows)
    rates = _rates(rows)
    keys = ("plots", "present", "matched", "predicted", "areas", "boundaries", "boundary_correct",
            "dH_correct", "center_correct", "type_correct")
    if "single_boundary_pass" in rates:
        keys += ("single_boundaries", "single_boundary_correct", "single_boundary_measured")
    counts = Counter()
    for row in rows:
        counts.update({k: row[k] for k in keys})
    out = dict(counts)
    for key, (numerator, *denoms) in rates.items():
        total = sum(counts[d] for d in denoms)
        out[key] = len(denoms) * counts[numerator] / total if total else (0.0 if key == "f1" else None)
    return out


def intervals(rows, *, resamples=2000, seed=0, baseline=None):
    """Percentile intervals. Each resampled seed carries its entire plot and all its events."""
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(rows), size=(resamples, len(rows)), dtype=np.int32)
    rates = _rates(rows)
    keys = {k for cols in rates.values() for k in cols}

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
        if _rates(baseline) != rates:
            raise ValueError("Paired intervals require the same boundary metric schema")
        previous = totals(baseline)
    result = {}
    for key, (numerator, *denoms) in rates.items():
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
            "Multiple panels" if panels > 1 else "Single panel",
            "Y labels hidden" if "y-numbers" in keys else "No y-numbers mutation",
            "Layout warnings" if warned else "No layout warnings")


def check_metrics(measured, saved):
    for key, value in measured.items():
        if key in ("ignored_anchors", "ignored_predictions") and key not in saved and value == 0:
            continue
        if key not in saved or value != saved[key]:
            raise ValueError(f"Metric differs after reading saved predictions: {key}")


def analyze_test(test, run, config, result, *, per_plot=None, strict=False):
    if test.fingerprint != result["test_fingerprint"]:
        raise ValueError("Wrong test split")
    threshold = result["threshold"]
    rows, groups, predictions = [], {}, []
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
                    panels = 1 + len(rec.get("panels", ()))
                    warned = bool(rec.get("layout_warnings"))
                    for group in strata(rec["selected_extra"], score["present"], panels, warned):
                        groups.setdefault(group, []).append(score)
        if next(plots, None) is not None or next(records, None) is not None:
            raise ValueError("Unexpected plots or predictions")
    diagnostics = {}
    measured = evaluate(all_plots, predictions, threshold, config["area_baseline"], boundary_groups=diagnostics)
    check_metrics(measured, result["geometry"])
    for key, total in (("boundary", "boundaries"), ("single_boundary", "single_boundaries")):
        if total not in measured:
            continue
        by_type = diagnostics[key + "_groups"].values()
        if (sum(g["total"] for g in by_type) != measured[total]
                or sum(g["correct"] for g in by_type) != measured[key + "_correct"]
                or sum(g["correct"] + g["outside"] for g in by_type) != measured[key + "_measured"]):
            raise ValueError("Inconsistent boundary diagnostics")
    if (sum(len(p["score"]) for p in predictions) != measured["predicted"] + measured["ignored_predictions"]
            or any(sum(row[k] for row in rows) != measured[k] for k in ("ignored_anchors", "ignored_predictions"))):
        raise ValueError("Inconsistent exclusion counts")
    analysis = dict(groups={k: pooled(v) for k, v in groups.items()}, intervals=intervals(rows),
                    cell_limit=float(CELL_LIMIT), **diagnostics)
    if strict or config.get("map_scale", 1) == 2:
        native = evaluate(all_plots, predictions, threshold, config["area_baseline"], map_scale=2)
        if config.get("map_scale", 1) == 2 and native != result["native_geometry"]:
            raise ValueError("Inconsistent native grid metrics")
        analysis["strict_geometry"] = native
    return analysis


def history(run):
    with (run / "log.csv").open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        keys = ("epoch", "seconds", "loss", "val_loss", "f1", "boundary_pass", "dH_pass", "threshold")
        if "single_boundary_pass" in (rows.fieldnames or ()):
            keys += ("single_boundary_pass",)
        # A replay can score only retained checkpoints. Missing measurements differ from zero.
        return [{k: None if (k.endswith("_pass") or k in ("threshold", "f1")) and row[k] == "" else float(row[k])
                 for k in keys}
                for row in rows]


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
        analysis = analyze_test(test, run, config, result)
    summary = dict(config=config, audit=audit["splits"], log=log, result=result,
                   updates=update_count(run, config), **analysis)
    write_json(out / "report.json", summary)
    print(out / "report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    build(ROOT / "runs" / args.name, ROOT / "reports" / args.name)
