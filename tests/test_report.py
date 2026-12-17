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
    ci = report.intervals(rows, resamples=500)
    assert ci["f1"] == [.5, 1.]  # resampling events separately could produce a zero
    assert ci == report.intervals(rows, resamples=500)
    assert report.strata(["a"] * 15, 24, 1, False)[:3] == ("8–15", "9–24", "Одна панель")
    assert report.strata(["y-numbers"] * 16, 49, 2, True)[0:4] == (
        "16–24", "49+", "Несколько панелей", "Без чисел по Y")
    empty = evaluate([chart()], [detections(chart())], .5)
    assert report.pooled([empty])["f1"] == 0
    assert report.intervals([empty, rows[1]])["f1"] == [0, 1]
    assert report.intervals([empty], resamples=5)["dH_pass"] is None


def test_overlay_uses_top_origin_and_same_assignment_for_both_marks():
    a = chart(.1, .2, .4)
    p = detections(a)
    p["point_y"][0] = .25
    a.targets["boundary_valid"][2] = 0
    v = report.overlay(a, p)
    assert len(v["matched"]) == 2
    assert v["extra"][0][0] == [.1, .75] and v["missed"][0][0] == [.1, .5]
    truth, prediction = v["matched"][0]
    assert truth[1:] == [[.15, .4], [.25, .6]] == prediction[1:][::-1]
    assert v["matched"][1][0] == [[.4, .5]]


def test_boundary_diagnostics_split_missed_centers_and_pair_errors_by_reference_type():
    a = chart(.1, .2, .4, .6, .9)
    a.targets["is_step"][2:4] = 1
    a.targets["boundary_valid"][4] = 0
    p = detections(a)
    p["event_frac"][0] += .035
    p["boundaries"][1, 0, 0] += 1 / 160
    p["boundaries"][2, 1, 1] += 1.01 / 96
    p["is_step"][:] = -1
    view = report.overlay(a, p)
    scores = dict(boundaries=4, boundary_correct=2, boundary_measured=3)
    assert report.pair_diagnostics([view], scores) == {
        "peak": dict(total=2, missed=1, outside=0, correct=1),
        "tg": dict(total=2, missed=0, outside=1, correct=1)}
    assert view["details"][-1] == [0, None]
    with pytest.raises(ValueError, match="boundary diagnostics"):
        report.pair_diagnostics([view], dict(scores, boundary_correct=1))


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


def test_report_rechecks_saved_per_plot_predictions_and_links(corpus, monkeypatch, tmp_path):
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
    page = (out / "index.html").read_text(encoding="utf-8")
    data = json.JSONDecoder().raw_decode(page.split("const run=", 1)[1])[0]
    assert len(data["views"]) == 2 and data["views"][1]["extra"] == []
    assert len(data["views"][1]["missed"]) == 1
    assert all((out / item["path"]).is_file() for item in data["views"])
    info = json.loads((out / "report.json").read_bytes())
    assert info["groups"]["1–8"]["f1"] == 2 / 3
    assert info["result"]["geometry"]["predicted"] == 1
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
