"""Compare saved PointNet runs on the same relabelled plots, with paired bootstrap intervals."""
import argparse
import json
from contextlib import closing
from pathlib import Path

from .common import DATA, ROOT
from .corpus import GeometrySet
from .geometry_metrics import evaluate
from .geometry_train import write_json
from .report import (RATES, analyze_test, check_metrics, from_prediction, history, intervals, pooled,
                     update_count, write_page)

SETTINGS = ("model", "epochs", "train", "val", "batch", "lr", "seed", "optimizer", "weight_decay",
            "clip", "scheduler", "steps", "pct_start", "amp_initial_scale")


def check_inputs(config, result, audit, *, old, scale):
    if config.get("map_scale", 1) != scale:
        raise ValueError("Unexpected map scale")
    original = audit["dataset"]["relabel"]["splits"]
    for split in ("train", "val", "test"):
        expected = original[split] if old else audit["splits"][split]["fingerprint"]
        if (result if split == "test" else config)[split + "_fingerprint"] != expected:
            raise ValueError(f"Different {split} split for {config['name']}")


def rescore(run, config, result, test):
    """Reproduce original metrics before applying the new masks to fixed detector outputs."""
    threshold = result["threshold"]
    with closing(GeometrySet(DATA / config["data"] / "test")) as original:
        if original.fingerprint != result["test_fingerprint"]:
            raise ValueError("Different source corpus")
        plots = original.plots()
        with (run / "predictions.jsonl").open(encoding="utf-8") as file:
            predictions = [from_prediction(json.loads(row), plot, threshold)
                           for row, plot in zip(file, plots, strict=True)]
        check_metrics(evaluate(plots, predictions, threshold, config["area_baseline"]), result["geometry"])
    scores = evaluate(test.plots(), predictions, threshold, config["area_baseline"])
    return dict(epoch=result["epoch"], threshold=threshold, test_fingerprint=test.fingerprint,
                source_test_fingerprint=result["test_fingerprint"], geometry=scores, rescored=True)


def paired(previous, current):
    if not previous or previous.keys() != current.keys():
        raise ValueError("Expected identical test seeds")
    before = [previous[seed] for seed in current]
    after = list(current.values())
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in ("present", "boundaries", "areas", "ignored_anchors")):
            raise ValueError("Different visibility masks")
    a, b = pooled(before), pooled(after)
    delta = {k: b[k] - a[k] if a[k] is not None and b[k] is not None else None for k in RATES}
    return dict(delta=delta, intervals=intervals(after, baseline=before))


def compare(data, baseline, standard, dense, out):
    audit = json.loads((out / "dataset.json").read_bytes())
    summaries, displays, deltas = [], [], []
    with closing(GeometrySet(data / "test")) as test:
        if test.fingerprint != audit["splits"]["test"]["fingerprint"]:
            raise ValueError("Different test split in audit")
        for i, run in enumerate((baseline, standard, dense)):
            config = json.loads((run / "config.json").read_bytes())
            result = json.loads((run / "test.json").read_bytes())
            check_inputs(config, result, audit, old=i == 0, scale=2 if i == 2 else 1)
            if i == 0:
                result = rescore(run, config, result, test)
            elif any(summaries[0]["config"][k] != config[k] for k in SETTINGS):
                raise ValueError("Different training settings")
            log = history(run)
            best = min(log, key=lambda row: row["val_loss"])
            if (len(log) != config["epochs"] or best["epoch"] != result["epoch"]
                    or best["threshold"] != result["threshold"]):
                raise ValueError("Inconsistent validation selection")
            rows = {}
            analysis, views = analyze_test(test, run, out, config, result, per_plot=rows, strict=True)
            if len(rows) != len(test):
                raise ValueError("Duplicate or missing test seeds")
            if i:
                deltas.append(paired(previous, rows))
            previous = rows
            summary = dict(config=config, log=log, result=result, updates=update_count(run, config), **analysis)
            summaries.append(summary)
            displays.append(dict(**summary, views=views))
            print(config["name"], {k: result["geometry"][k] for k in RATES}, flush=True)
    write_json(out / "report.json", dict(audit=audit["splits"], models=summaries, deltas=deltas))
    write_page(out, dict(audit=audit["splits"], models=displays, deltas=deltas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--standard", required=True)
    parser.add_argument("--dense", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(DATA / args.data, ROOT / "runs" / args.baseline, ROOT / "runs" / args.standard,
            ROOT / "runs" / args.dense, args.output)
