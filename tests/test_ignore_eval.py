"""Visibility masks affect false positives only after matching the visible anchors."""
import numpy as np
import pytest

from cnn_reader.common import MAP_H, MAP_W
from cnn_reader.geometry_metrics import GRID, evaluate, select_threshold
from cnn_reader.geometry_reader import calibrate, ignored_predictions
from .test_geometry_metrics import chart, detections


def hide(plot, *rows):
    t = plot.targets
    t["ignored"] = np.zeros_like(t["present"])
    t["ignored"][list(rows)] = 1
    t["present"][list(rows)] = 0
    return plot


def test_hidden_duplicates_do_not_count_as_targets_false_positives_or_groups():
    p = hide(chart(.25, .5, .75, curves=[0, 1, 0]), 1)
    d = detections(chart(.25, .5, .501, .75, curves=[0, 1, 2, 0]))
    answers = calibrate([p], d)
    assert ignored_predictions(p, d, answers).tolist() == [False, True, True, False]
    m = evaluate([p], [d], .5, area_baseline=.01)
    assert m["ignored_predictions"] == 2 and m["ignored_anchors"] == 1
    assert m["events"] == 3 and m["predicted"] == m["matched"] == m["present"] == 2
    assert m["peaks"] == m["boundaries"] == m["areas"] == m["dH_measured"] == 2
    assert m["count"] == m["curves"] == m["grouped"] == m["pairs"] == m["f1"] == 1
    assert m["pairs_total"] == 1
    assert d["plot"].shape == (4,)  # no mutation of raw predictions


def test_visible_match_takes_priority_over_a_closer_hidden_center():
    p = hide(chart(.25, .253), 1)
    d = detections(chart(.253))
    answers = calibrate([p], d)
    assert answers[0]["event_row"] == 0
    assert not ignored_predictions(p, d, answers).any()
    m = evaluate([p], [d], .5)
    assert m["matched"] == 1 and m["ignored_predictions"] == 0
    assert m["f1"] == 1
    p.targets["boundary_valid"][0] = p.targets["area_valid"][0] = 0
    m = evaluate([p], [d], .5)
    assert m["boundaries"] == m["areas"] == 0 and m["matched"] == 1
    assert m["boundary_pass"] is m["dH_pass"] is None


def test_only_hidden_targets_have_no_matches_and_keep_unrelated_detections():
    p = hide(chart(.25), 0)
    d = detections(chart(.25, .25, .25, .25))
    d["point_y"][1:] += np.array([1, 1.01, 2]) / MAP_H
    d["event_frac"][1] += 1 / MAP_W
    d["score"][-1] = .25
    m = evaluate([p], [d], .5)
    assert m["matched"] == m["present"] == 0
    assert m["ignored_predictions"] == 2 and m["predicted"] == 1
    assert m["precision"] == m["f1"] == m["count"] == m["grouped"] == 0
    assert m["recall"] is m["type"] is None
    assert select_threshold([p], [d]) == .05
    q, good = chart(.8), detections(chart(.8))
    good["score"].fill(.85)
    # On a hidden-only graph the two unrelated detections force a higher threshold.
    assert select_threshold([p, q], [d, good]) == .80
    d["score"][2:] = 0
    assert select_threshold([p, q], [d, good]) == .05
    assert evaluate([p], [d], .5)["grouped"] == 1


def test_native_gate_scales_both_coordinates_without_changing_calibration():
    p = hide(chart(.1, .2, .4, .6, .8), 4)
    d = detections(p)
    d["event_frac"][[0, 4]] += .75 / MAP_W
    d["point_y"][1] += .75 / MAP_H
    d["boundaries"][2, 0] += [.5 / MAP_W, -.5 / MAP_H]
    d["boundaries"][3, 1, 1] += .75 / MAP_H
    base = evaluate([p], [d], .5)
    native = evaluate([p], [d], .5, map_scale=2)
    assert base["matched"] == base["boundary_correct"] == 4 and base["ignored_predictions"] == 1
    assert native["predicted"] == 5 and native["matched"] == 2 and native["ignored_predictions"] == 0
    assert native["boundary_correct"] == 1 and native["boundary_mae_cells"] == pytest.approx(1.25)
    assert native["center_mae"] == 0 and native["dH_medape"] == pytest.approx(0)
    answers = calibrate([p], d, map_scale=2)
    assert [a and a["event_row"] for a in answers] == [None, None, 2, 3, None]
    assert not ignored_predictions(p, d, answers, map_scale=2).any()


def test_threshold_does_not_depend_on_detection_order_in_distance_ties():
    p = hide(chart(.5, .509), 1)
    d = detections(chart(.5 - 1 / 256, .5 + 1 / 256, .9))
    d["score"][:] = [.7, .55, .4]
    other = {k: v[::-1] for k, v in d.items()}
    for candidate in (d, other):
        assert evaluate([p], [candidate], .5)["f1"] == 1
        assert select_threshold([p], [candidate]) == .45


def test_threshold_agrees_with_exhaustive_search_under_dense_occlusion():
    rng = np.random.default_rng(42)
    for _ in range(24):
        plots, predictions = [], []
        for n in (0, 4, 8):
            xs = .5 + rng.integers(-3, 4, n) / 256
            plots.append(hide(chart(*xs), *np.flatnonzero(rng.random(n) < .5)))
            d = detections(chart(*(.5 + rng.integers(-5, 6, 8) / 256)))
            d["score"][:] = rng.choice(GRID, 8)
            predictions.append(d)
        expected = max(GRID, key=lambda a: evaluate(plots, predictions, float(a))["f1"])
        assert select_threshold(plots, predictions) == expected


def test_invalid_ignored_anchors_and_scales_fail_explicitly():
    p = chart(.5, .7)
    d = detections(p)
    for invalid in (np.array([0]), np.array([np.nan, 0]), np.array([1, 0])):
        p.targets["ignored"] = invalid
        with pytest.raises(ValueError, match="ignored"):
            select_threshold([p], [d])
        with pytest.raises(ValueError, match="ignored"):
            evaluate([p], [d], .5)
    with pytest.raises(ValueError, match="map_scale"):
        evaluate([], [], .5, map_scale=0)
    with pytest.raises(ValueError, match="map_scale"):
        calibrate([p], d, map_scale=3)
