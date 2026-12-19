"""Reproduce the geometry report from predictions without starting a network."""
import json
from contextlib import closing

import numpy as np
import pytest
import torch

from cnn_reader import report
from cnn_reader.corpus import GeometrySet
from cnn_reader.geometry_metrics import evaluate
from cnn_reader.geometry_train import write_json, write_predictions
from .test_corpus import corpus
from .test_geometry_metrics import chart, detections


def test_seed_bootstrap_and_strata():
    a, b = chart(.3, .7), chart(.1)
    p, q = detections(a), detections(b)
    p["event_frac"][0] += .2
    rows = [evaluate([a], [p], .5), evaluate([b], [q], .5)]
    assert report.pooled(rows)["f1"] == 2 / 3
    assert report.pooled(iter(rows)) == report.pooled(rows)
    ci = report.intervals(rows, resamples=500)
    assert ci["f1"] == [.5, 1.]  # resampling events separately could produce a zero
    assert ci == report.intervals(rows, resamples=500)
    assert "single_boundary_pass" not in ci and "single_boundaries" not in report.pooled(rows)
    assert report.strata(["a"] * 15, 24, 1, False) == (
        "8–15", "9–24", "Single panel", "No y-numbers mutation", "No layout warnings")
    assert report.strata(["y-numbers"] * 16, 49, 2, True) == (
        "16–24", "49+", "Multiple panels", "Y labels hidden", "Layout warnings")
    empty = evaluate([chart()], [detections(chart())], .5)
    assert report.pooled([empty])["f1"] == 0
    assert report.intervals([empty, rows[1]])["f1"] == [0, 1]
    assert report.intervals([empty], resamples=5)["dH_pass"] is None


def test_single_boundary_groups_and_intervals_exclude_pairs_and_hidden_centers():
    a = chart(.1, .2, .4, .6, .8, .9)
    t = a.targets
    t["present"][-1] = 0
    t["ignored"] = 1 - t["present"]
    t["endpoint_valid"] = np.array([[1, 0], [0, 1], [0, 0], [1, 1], [0, 1], [0, 0]], dtype=bool)
    t["boundary_valid"][:] = t["area_valid"][:] = t["endpoint_valid"].all(axis=1)
    t["is_step"][1] = 1
    a.truth[1]["tg_C"] = a.truth[1].pop("peak_C")
    p = detections(a)
    # First prediction passes the gate, but Smooth L1 selects the second one (1.28 cells).
    p["boundaries"][0] = [[.056, .608], [.058, .6]]
    p["point_y"][4] = .9
    groups = {}
    scores = evaluate([a], [p], .5, boundary_groups=groups)
    assert scores == evaluate([a], [p], .5)
    assert scores["ignored_predictions"] == 1
    assert groups["single_boundary_groups"] == {
        "peak": dict(total=2, missed=1, outside=1, correct=0),
        "tg": dict(total=1, missed=0, outside=0, correct=1)}
    assert groups["boundary_groups"]["peak"] == dict(total=1, missed=0, outside=0, correct=1)
    b = chart(.5)
    b.targets["endpoint_valid"] = np.ones((1, 2), dtype=bool)
    other = evaluate([b], [detections(b)], .5)
    rows = [scores, other]
    pooled = report.pooled(rows)
    assert report.pooled(iter(rows)) == pooled
    assert pooled["single_boundaries"] == 3 and pooled["single_boundary_measured"] == 2
    assert pooled["single_boundary_correct"] == 1 and pooled["single_boundary_pass"] == 1 / 3
    assert pooled["boundaries"] == 2 and pooled["boundary_pass"] == 1
    assert report.intervals(rows, resamples=500)["single_boundary_pass"] == [1 / 3, 1 / 3]
    assert report.intervals([other], resamples=5)["single_boundary_pass"] is None
    with pytest.raises(ValueError, match="Mixed"):
        report.pooled([scores, evaluate([chart()], [detections(chart())], .5)])


def test_boundary_diagnostics_split_missed_centers_and_pair_errors_by_reference_type():
    a = chart(.1, .2, .4, .6, .9)
    a.targets["is_step"][2:4] = 1
    for row in a.truth[2:4]:
        row["tg_C"] = row.pop("peak_C")
    a.targets["boundary_valid"][4] = 0
    a.targets["area_valid"][2:] = 0
    p = detections(a)
    p["event_frac"][0] += .035
    p["boundaries"][1, 0, 0] += 1 / 160
    p["boundaries"][2, 1, 1] += 1.01 / 96
    p["is_step"][:] = -1
    groups = {}
    scores = evaluate([a], [p], .5, boundary_groups=groups)
    assert scores["boundary_correct"] == 2 and scores["boundary_measured"] == 3
    assert groups == {"boundary_groups": {
        "peak": dict(total=2, missed=1, outside=0, correct=1),
        "tg": dict(total=2, missed=0, outside=1, correct=1)}}


def test_update_count_uses_successful_steps_and_checks_optimizer(tmp_path):
    config = dict(epochs=1, steps=4)
    assert report.update_count(tmp_path, config) is None
    state = dict(config=config, epoch=1, scheduler={"last_epoch": 3},
                 optimizer={"state": {0: {"step": torch.tensor(3.)}}})
    torch.save(state, tmp_path / "last.pt")
    assert report.update_count(tmp_path, config) == 3
    state["scheduler"]["last_epoch"] = 4
    torch.save(state, tmp_path / "last.pt")
    with pytest.raises(ValueError, match="training checkpoint"):
        report.update_count(tmp_path, config)


@pytest.mark.parametrize("rates,pair,single", [(",.25", None, .25), ("0,", 0., None)])
def test_history_preserves_undefined_and_zero_boundary_rates(tmp_path, rates, pair, single):
    (tmp_path / "log.csv").write_text(
        "epoch,seconds,loss,val_loss,f1,boundary_pass,single_boundary_pass,dH_pass,threshold\n"
        f"1,80,2,3,.75,{rates},,.5\n")
    row, = report.history(tmp_path)
    assert row["boundary_pass"] == pair
    assert row["single_boundary_pass"] == single
    assert row["dH_pass"] is None


def test_history_keeps_losses_when_only_selected_weights_were_scored(tmp_path):
    (tmp_path / "log.csv").write_text(
        "epoch,seconds,loss,val_loss,f1,boundary_pass,dH_pass,threshold\n"
        "1,80,2,3,,,,\n2,82,1,2,0,0,,.55\n")
    first, selected = report.history(tmp_path)
    assert first["val_loss"] == 3 and first["f1"] is first["threshold"] is None
    assert selected["f1"] == 0 and selected["threshold"] == .55


def test_report_rechecks_saved_per_plot_predictions(corpus, monkeypatch, tmp_path):
    monkeypatch.setattr(report, "DATA", tmp_path)
    run, out = tmp_path / "run", tmp_path / "report"
    run.mkdir()
    out.mkdir()
    with closing(GeometrySet(corpus / "test")) as test:
        plots = test.plots()
        predictions = [{k: v.astype(np.float32) for k, v in detections(p).items()} for p in plots]
        predictions[1]["score"].fill(.1)
        threshold = .5
        scores = evaluate(plots, predictions, threshold, .0068)
        write_predictions(run / "predictions.jsonl", plots, predictions, threshold)
        write_json(run / "test.json", dict(geometry=scores, threshold=threshold, epoch=1,
                                          test_fingerprint=test.fingerprint))
        write_json(run / "config.json", dict(data="set", area_baseline=.0068, train_fingerprint="tr",
                                            val_fingerprint="v", train=3, val=2))
        audit = {k: dict(fingerprint=v, histograms=dict(mutators={"y-numbers": 1}))
                 for k, v in (("train", "tr"), ("val", "v"), ("test", test.fingerprint))}
        write_json(out / "dataset.json", dict(splits=audit))
    (run / "log.csv").write_text("epoch,seconds,loss,val_loss,f1,boundary_pass,dH_pass,threshold\n"
                                 "1,80,2,3,.75,.9,.8,.5\n")
    report.build(run, out)
    assert {f.name for f in out.iterdir()} == {"dataset.json", "report.json"}
    info = json.loads((out / "report.json").read_bytes())
    assert info["groups"]["1–8"]["f1"] == 2 / 3
    assert info["result"]["geometry"]["predicted"] == 1
    assert "single_boundary_pass" not in info["log"][0]
    assert info["boundary_groups"]["peak"] == dict(total=2, missed=1, outside=0, correct=1)
    assert info["groups"]["Single panel"]["boundary_pass"] == .5
    assert info["intervals"]["boundary_pass"] == [0, 1]
    path = run / "predictions.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    rows[0]["predictions"]["log_area"][0] += .02
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Metric differs.*dH_medape"):
        report.build(run, out)
    rows[0]["predictions"]["event_frac"][0] = .9
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Metric differs"):
        report.build(run, out)
    rows[0]["digest"] = "mismatch"
    with pytest.raises(ValueError, match="Different prediction"):
        report.from_prediction(rows[0], plots[0], threshold)
