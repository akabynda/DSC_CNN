"""Evaluation with one visible boundary, both visible, or neither."""
import numpy as np
import pytest
import torch

from cnn_reader.common import MAP_H, MAP_W
from cnn_reader.geometry_metrics import evaluate
from cnn_reader.geometry_reader import calibrate, single_prediction_index
from cnn_reader.models import X_SCALE, Y_SCALE
from .test_geometry_metrics import chart, detections


def _mask(plot, visible):
    t = plot.targets
    t["endpoint_valid"] = np.asarray(visible, dtype=bool)
    t["boundary_valid"][:] = t["endpoint_valid"].all(axis=1)
    t["area_valid"][:] *= t["boundary_valid"]


def test_assignment_matches_scaled_smooth_l1_and_breaks_ties_spatially():
    rng = np.random.default_rng(42)
    pairs = rng.uniform(0.47, 0.53, (100, 2, 2)).astype(np.float32)
    target = np.array([0.5, 0.5], dtype=np.float32)
    scale = torch.tensor([X_SCALE, Y_SCALE])
    expected = torch.nn.functional.smooth_l1_loss(
        torch.from_numpy(pairs) * scale, torch.from_numpy(target).expand(pairs.shape) * scale,
        reduction="none").mean(-1).argmin(-1)
    assert [single_prediction_index(p, target) for p in pairs] == expected.tolist()
    for pair in (np.array([[0.25, 0.5], [0.75, 0.5]]), np.array([[0.5, 0.25], [0.5, 0.75]])):
        assert single_prediction_index(pair, target) == 0
        assert single_prediction_index(pair[::-1], target) == 1
    with pytest.raises(ValueError):
        single_prediction_index(pairs[0], [np.nan, 0])
    with pytest.raises(ValueError):
        single_prediction_index(pairs[:2], target)


@pytest.mark.parametrize("endpoint", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_one_point_calibrates_and_scores_the_same_prediction_even_when_it_fails(endpoint, reverse):
    p = chart(0.5)
    _mask(p, [[endpoint == 0, endpoint == 1]])
    d = detections(p)
    target = p.targets["boundaries"][0, endpoint]
    # First would pass in map cells. Second minimizes Smooth L1 and must fail.
    pair = target + np.array([[0.9, 0.9], [1.1, 0]]) / [MAP_W, MAP_H]
    d["boundaries"][0] = pair[::-1] if reverse else pair
    p.targets["boundaries"][0, 1 - endpoint] = np.nan
    answer, = calibrate([p], d)
    assert answer["boundary_C"] == pytest.approx((512 * pair[1, 0],))
    assert answer["dH"] is None
    m = evaluate([p], [d], 0.5)
    assert m["single_boundaries"] == m["single_boundary_measured"] == 1
    assert m["single_boundary_mae_cells"] == pytest.approx(1.1)
    assert m["single_boundary_pass"] == m["single_boundary_correct"] == 0
    assert m["boundaries"] == m["areas"] == m["dH_measured"] == 0
    assert m["boundary_pass"] is m["dH_pass"] is None


def test_mixed_plot_separates_full_pairs_and_counts_missed_single_in_denominator():
    p = chart(0.2, 0.4, 0.6, 0.8)
    _mask(p, [[1, 0], [0, 1], [1, 1], [0, 0]])
    d = detections(p)
    d["boundaries"][0, 1] += [1 / MAP_W, -1 / MAP_H]
    d["event_frac"][1] += 3 / MAP_W
    answers = calibrate([p], d)
    assert answers[1] is None
    assert len(answers[2]["boundary_C"]) == 2 and answers[2]["dH"] == pytest.approx(5.12)
    assert answers[3]["boundary_C"] is answers[3]["dH"] is None
    m = evaluate([p], [d], 0.5)
    assert m["present"] == 4 and m["matched"] == 3
    assert m["boundaries"] == m["boundary_pass"] == m["areas"] == m["dH_pass"] == 1
    assert m["single_boundaries"] == 2 and m["single_boundary_pass"] == 0.5
    assert m["single_boundary_measured"] == m["single_boundary_correct"] == 1
    assert m["single_boundary_mae_cells"] == pytest.approx(1)
    fine = evaluate([p], [d], 0.5, map_scale=2)
    assert fine["single_boundary_mae_cells"] == pytest.approx(2)
    assert fine["single_boundary_pass"] == 0


def test_empty_cohort_and_legacy_metric_schema():
    p = chart(0.5)
    d = detections(p)
    old = evaluate([p], [d], 0.5)
    assert not any(k.startswith("single_") for k in old)
    _mask(p, [[1, 1]])
    assert evaluate([p], [d], 0.5) == dict(
        old, single_boundaries=0, single_boundary_measured=0, single_boundary_correct=0,
        single_boundary_pass=None, single_boundary_mae_cells=None)
    _mask(p, [[1, 0]])
    missed = evaluate([p], [d], 0.9)
    assert missed["single_boundaries"] == 1 and missed["single_boundary_pass"] == 0
    assert missed["single_boundary_measured"] == 0 and missed["single_boundary_mae_cells"] is None
