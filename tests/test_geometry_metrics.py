"""Synthetic detections with known center, area and grouping errors."""
import json

import numpy as np
import pytest

from cnn_reader import geometry_metrics, models
from cnn_reader.common import MAP_H, MAP_W
from cnn_reader.geometry import Oracle, Plot, make_plot
from cnn_reader.geometry_metrics import evaluate, select_threshold
from .test_geometry import example


def chart(*xs, curves=None):
    """Unrotated frame with 512 K across the width, 1 W/g vertically and 1 K/s."""
    x = np.asarray(xs, dtype=float)
    n = len(x)
    y = np.full(n, 0.5)
    center = np.column_stack((x, y))
    t = dict(event_frac=x, point_y=y, present=((x >= 0) & (x < 1)).astype(float),
             boundaries=center[:, None, :] + [[-0.05, 0.1], [0.05, -0.1]],
             curve=np.arange(n) if curves is None else np.asarray(curves),
             boundary_valid=np.ones(n), area_valid=np.ones(n), is_step=np.zeros(n), visual_up=np.zeros(n),
             log_area=np.full(n, -2.0))
    o = Oracle(((0, 1), (1, 1), (1, 0), (0, 0)), (0, 512), (0, 1),
               "°C", "W/g", False, 1, 5, 60, True, "heating")
    truth = tuple(dict(type_id=0, peak_C=512 * value, dH=5.12) for value in x)
    return Plot(1, "test.png", 512, 512, t, (o,) * n, truth, None)


def detections(plot):
    t = plot.targets
    n = len(plot.truth)
    return dict(plot=np.zeros(n), score=np.full(n, 0.75, dtype=np.float32),
                event_frac=t["event_frac"].copy(), point_y=t["point_y"].copy(),
                boundaries=t["boundaries"][:, ::-1].copy(), log_area=t["log_area"] - models.LOG_AREA_CENTER,
                tag=np.repeat(t["curve"][:, None], models.TAG_SIZE, axis=1).astype(float),
                is_step=2 * t["is_step"] - 1, visual_up=2 * t["visual_up"] - 1)


def test_rotated_oracle_steps_and_baselines_use_same_detections():
    plots = []
    for seed, step in [(8, False), (9, True)]:
        record, row = example(seed=seed, step=step)
        plots.append(make_plot(record, [row]))
    pred = [detections(p) for p in plots]
    m = evaluate(plots, pred, 0.75, area_baseline=0.0136)
    assert m["events"] == m["matched"] == m["boundaries"] == 2
    assert m["peaks"] == m["steps"] == m["areas"] == m["dH_measured"] == 1
    assert m["type"] == m["tg_pass"] == m["peak_C_pass"] == m["dH_pass"] == m["boundary_pass"] == 1
    assert m["boundary_mae_cells"] == m["boundary_baseline_pass"] == m["dH_baseline_pass"] == 0
    assert m["dH_baseline_medape"] == pytest.approx(100)
    assert m["center_mae"] == pytest.approx(0)
    json.dumps(m, allow_nan=False)


def test_detection_count_is_distinct_from_matching_and_task_denominators():
    p = chart(0.2, 1.2, 0.4, 0.6)
    p.targets["boundary_valid"][2] = p.targets["area_valid"][2] = 0
    d = detections(p)
    d["score"][3] = 0.1
    d["event_frac"][1] = 0.201  # Duplicate detection near the first peak.
    d["is_step"][0] = 1  # No heat reported on this detected peak.
    m = evaluate([p], [d], 0.5, area_baseline=0.01)
    assert m["events"] == 4 and m["present"] == m["predicted"] == 3
    assert m["count"] == 1 and m["matched"] == 2 and m["grouped"] == 0
    assert m["precision"] == m["recall"] == m["f1"] == m["center_pass"] == 2 / 3
    assert m["type"] == 1 / 3
    assert m["boundaries"] == m["areas"] == 2
    assert m["boundary_measured"] == m["areas_matched"] == 1
    assert m["boundary_pass"] == 0.5 and m["dH_pass"] == m["dH_baseline_pass"] == 0
    assert m["dH_measured"] == 0 and m["dH_medape"] is None


def test_boundaries_must_match_as_whole_points_and_temperature_uses_kelvin():
    p = chart(0.25, 0.50, 0.75)
    d = detections(p)
    d["event_frac"] += np.array([2, 2.5, 0]) / 512
    d["boundaries"][0, 0] += [1 / MAP_W, -1 / MAP_H]
    d["boundaries"][1, 0, 0] += 1.01 / MAP_W
    d["boundaries"][2, :, 1] = d["boundaries"][2, ::-1, 1]
    d["log_area"] += np.log10([1.09, 1.11, 0.5])
    m = evaluate([p], [d], 0.5)
    assert m["matched"] == 3 and m["center_pass"] == 2 / 3
    assert m["center_mae"] == pytest.approx(1.5)
    assert m["boundary_pass"] == m["dH_pass"] == 1 / 3
    assert m["dH_medape"] == pytest.approx(11)
    assert m["dH_baseline_pass"] is None


def test_grouping_by_tags_compares_pairs_after_matching():
    p = chart(0.2, 1.2, 0.4, 0.6, curves=[0, 2, 0, 1])
    d = detections(p)
    d["score"][1] = 0.1
    d = {k: v[::-1] for k, v in d.items()}
    good = evaluate([p], [d], 0.5)
    assert good["grouped"] == good["pairs"] == good["curves"] == 1
    d["tag"][1] = d["tag"][0]
    bad = evaluate([p], [d], 0.5)
    assert bad["pairs_total"] == 3 and bad["pairs_right"] == 1
    assert bad["grouped"] == 0 and bad["curves"] == 1


def test_empty_images_false_positives_and_empty_subsets_are_serializable():
    p = chart()
    empty = evaluate([p], [detections(p)], 0.5)
    assert empty["empty_plots"] == empty["count"] == empty["grouped"] == 1
    assert empty["precision"] is empty["recall"] is empty["boundary_pass"] is empty["pairs"] is None
    mixed = evaluate([p, chart(0.3)], [detections(chart(0.5)), detections(chart(0.3))], 0.5)
    assert mixed["count"] == mixed["precision"] == 0.5
    assert mixed["recall"] == 1 and mixed["f1"] == 2 / 3
    subset = evaluate([], [], 0.5)
    assert subset["f1"] == 0 and subset["count"] is None
    json.dumps([empty, mixed, subset], allow_nan=False)


def test_missing_detections_fail_available_tasks_without_inventing_errors():
    p = chart(0.25, 0.6)
    m = evaluate([p], [detections(chart())], 0.5)
    assert m["curves"] == m["grouped"] == m["count"] == m["recall"] == 0
    assert m["boundary_pass"] == m["dH_pass"] == m["center_pass"] == m["type"] == 0
    assert m["boundary_mae_cells"] is m["dH_medape"] is m["center_mae"] is None
    p.truth[0]["dH"] = 0
    with pytest.raises(ValueError, match="invalid enthalpy"):
        evaluate([p], [detections(chart())], 0.5)


def test_threshold_matches_exhaustive_search_with_crowded_centers_and_distant_detections(monkeypatch):
    p = chart(0.25, 0.26, 1.5)
    d = detections(chart(0.255, 0.245, *np.linspace(0.4, 0.9, 500)))
    # The first detection could match either target. Both are needed to maximize F1.
    d["score"][:2] = [0.75, 0.60]
    d["score"][2:] = 0.50
    extra = detections(chart(0.1))
    extra["score"][:] = 0.55
    truth = np.array([[0.25, 0.5], [0.26, 0.5]])
    xy = np.column_stack((d["event_frac"], d["point_y"]))
    scores = {}
    for tick in range(1, 20):
        threshold = tick / 20
        candidates = xy[d["score"] >= threshold]
        hits, _ = models.match_centers(truth, candidates)
        n = len(candidates) + int((extra["score"] >= threshold).sum())
        scores[threshold] = 2 * len(hits) / (len(truth) + n)

    def small_match(events, answers):
        assert len(answers) <= 2
        return models.match_centers(events, answers)

    monkeypatch.setattr(geometry_metrics, "match_centers", small_match)
    best = select_threshold((p, chart()), [d, extra])
    assert best == max(scores, key=scores.get) == 0.60
    assert evaluate((p, chart()), [d, extra], best)["f1"] == 1
    assert select_threshold((chart(),), [detections(chart())]) == 0.05


def test_bad_inputs_do_not_silently_change_the_evaluation_set():
    p = chart(0.3)
    d = detections(p)
    with pytest.raises(ValueError):
        evaluate([p], [], 0.5)
    with pytest.raises(ValueError):
        evaluate([p], [d], 0.5, area_baseline=0)
    d["score"][:] = np.nan
    with pytest.raises(ValueError, match="scores"):
        select_threshold([p], [d])
    with pytest.raises(ValueError, match="scores"):
        evaluate([p], [d], 0.5)
