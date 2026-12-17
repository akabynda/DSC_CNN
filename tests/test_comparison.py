"""Reproduce the unmasked run before comparing on identical inputs and plot-level resamples."""
import csv
import io
import json
from contextlib import closing

import numpy as np
import pytest

from cnn_reader import compare_maps, relabel, synthesis
from cnn_reader.corpus import GeometrySet
from cnn_reader.dataset_audit import check_split
from cnn_reader.geometry_metrics import evaluate
from cnn_reader.geometry_train import write_json, write_predictions
from .test_geometry_metrics import chart, detections
from .test_relabel import replay_set


def test_paired_resampling_aligns_seeds_and_retains_dependence():
    a, b = chart(.3, .7), chart(.1)
    p, q = detections(a), detections(b)
    p["event_frac"][0] += .2
    before = {5: evaluate([a], [p], .5), 1: evaluate([b], [q], .5)}
    same = compare_maps.paired(before, {1: before[1], 5: before[5]})
    assert same["intervals"]["f1"] == [0, 0]
    assert "single_boundary_pass" not in same["delta"]
    after = {1: before[1], 5: evaluate([a], [detections(a)], .5)}
    delta = compare_maps.paired(before, after)
    assert delta["delta"]["f1"] == pytest.approx(1/3)
    assert delta["intervals"]["f1"] == [0., .5]
    with pytest.raises(ValueError, match="seeds"):
        compare_maps.paired(before, {5: before[5]})
    after[5]["boundaries"] = 1
    with pytest.raises(ValueError, match="visibility"):
        compare_maps.paired(before, after)


def test_paired_single_boundaries_share_plot_draws_and_require_equal_denominators():
    a = chart(.3, .7)
    a.targets["endpoint_valid"] = np.array([[True, False], [False, True]])
    a.targets["boundary_valid"][:] = a.targets["area_valid"][:] = 0
    p = detections(a)
    p["event_frac"][0] += .2
    before = {5: evaluate([a], [p], .5)}
    after = {5: evaluate([a], [detections(a)], .5)}
    result = compare_maps.paired(before, after)
    assert result["delta"]["single_boundary_pass"] == .5
    assert result["intervals"]["single_boundary_pass"] == [.5, .5]
    assert result["intervals"]["boundary_pass"] is None
    after[5]["single_boundaries"] = 1
    with pytest.raises(ValueError, match="visibility"):
        compare_maps.paired(before, after)


def save_run(run, folder, audit, i):
    run.mkdir()
    fingerprints = audit["dataset"]["relabel"]["splits"] if not i else {
        k: v["fingerprint"] for k, v in audit["splits"].items()}
    config = dict.fromkeys(compare_maps.SETTINGS, 1)
    config.update(data=folder.name, name=run.name, train_fingerprint=fingerprints["train"],
                  val_fingerprint=fingerprints["val"], area_baseline=.0068)
    if i:
        config["map_scale"] = i
    write_json(run / "config.json", config)
    with closing(GeometrySet(folder / "test")) as test:
        plots = test.plots()
        predictions = [{k: v.astype(np.float32) for k, v in detections(p).items()} for p in plots]
        if i == 2:
            predictions[1]["event_frac"] += .004
        scores = evaluate(plots, predictions, .5, .0068)
        if i == 0:
            del scores["ignored_anchors"], scores["ignored_predictions"]
        result = dict(geometry=scores, threshold=.5, epoch=1, test_fingerprint=test.fingerprint)
        if i == 2:
            result["native_geometry"] = evaluate(plots, predictions, .5, .0068, map_scale=2)
        write_predictions(run / "predictions.jsonl", plots, predictions, .5)
        write_json(run / "test.json", result)
    (run / "log.csv").write_text("epoch,seconds,loss,val_loss,f1,boundary_pass,dH_pass,threshold\n"
                                 "1,80,2,3,.75,.9,.8,.5\n")


def test_compare_stored_runs_replays_old_metrics_and_enforces_provenance(replay_set, monkeypatch, tmp_path):
    source, target, _ = replay_set
    monkeypatch.setattr(compare_maps, "DATA", tmp_path)
    render = synthesis.render

    def cover_points(job):
        item = render(job)
        if job[0] in (900, 901):
            point = "peak" if job[0] == 900 else "end"
            rec = json.loads(item["record"])
            rec["curves"][0]["events"][0]["reference"]["points"][point].update(hidden=True)
            row = next(csv.DictReader(io.StringIO(item["csv"]), synthesis.COLUMNS))
            row[point + "_hidden"] = True
            out = io.StringIO(newline="")
            csv.DictWriter(out, synthesis.COLUMNS).writerow(row)
            item.update(record=json.dumps(rec), csv=out.getvalue())
        return item

    monkeypatch.setattr(synthesis, "render", cover_points)
    relabel.relabel(source, target, 1)
    out = tmp_path / "report"
    out.mkdir()
    desc = json.loads((target / "dataset.json").read_bytes())
    splits = {k: check_split(target / k, desc["plan"], set()) for k in ("train", "test")}
    # This two-split fixture needs only a validation fingerprint to verify the saved configuration.
    desc["relabel"]["splits"]["val"] = "old-val"
    splits["val"] = dict(fingerprint="new-val")
    audit = dict(dataset=desc, splits=splits)
    write_json(out / "dataset.json", audit)
    runs = [tmp_path / f"model{i}" for i in range(3)]
    for i, run in enumerate(runs):
        save_run(run, target if i else source, audit, i)
    original = (runs[0] / "test.json").read_bytes()
    compare_maps.compare(target, *runs, out)
    assert {f.name for f in out.iterdir()} == {"dataset.json", "report.json"}
    assert (runs[0] / "test.json").read_bytes() == original
    summary = json.loads((out / "report.json").read_bytes())
    assert all(m["result"]["geometry"]["ignored_predictions"] == 1 for m in summary["models"])
    assert summary["models"][0]["result"]["rescored"]
    assert summary["models"][2]["result"]["geometry"]["f1"] == 1
    assert summary["models"][2]["strict_geometry"]["f1"] == 0
    assert summary["deltas"][1]["intervals"]["f1"] == [0, 0]
    for model in summary["models"]:
        assert model["groups"]["Single panel"]["single_boundary_pass"] == 1
        assert model["intervals"]["single_boundary_pass"] == [1, 1]
        assert model["single_boundary_groups"]["peak"] == dict(total=1, missed=0, outside=0, correct=1)
        assert model["boundary_groups"]["peak"]["total"] == 0
    assert summary["models"][2]["strict_geometry"]["single_boundary_pass"] == 0
    assert summary["deltas"][1]["intervals"]["single_boundary_pass"] == [0, 0]
    config = json.loads((runs[2] / "config.json").read_bytes())
    write_json(runs[2] / "config.json", dict(config, seed=82))
    with pytest.raises(ValueError, match="settings"):
        compare_maps.compare(target, *runs, out)
    write_json(runs[2] / "config.json", dict(config, val_fingerprint="other"))
    with pytest.raises(ValueError, match="Different val"):
        compare_maps.compare(target, *runs, out)
    wrong = json.loads(original)
    wrong["geometry"]["present"] = 1
    write_json(runs[0] / "test.json", wrong)
    with pytest.raises(ValueError, match="Metric differs"):
        compare_maps.compare(target, *runs, out)
