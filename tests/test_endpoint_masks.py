"""Use the same observations to check supervision and test denominators."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from cnn_reader.dataset_audit import visibility_stats
from cnn_reader.geometry import make_plot
from cnn_reader.geometry_metrics import evaluate
from cnn_reader.geometry_reader import calibrate
from .test_geometry_metrics import detections
from .test_visibility_targets import labelled


def example(step, hidden):
    rec, row, refs = labelled(step)
    rec["image"]["visibility"] = "opaque-blocks-v1"
    for (name, point), hide in zip(refs.items(), hidden, strict=True):
        del point["occluded"], row[name + "_occluded"]
        row[name + "_hidden"] = point["hidden"] = hide
    return rec, row, refs


@pytest.mark.parametrize("step,center,a,b", list(product((False, True), repeat=4)))
def test_current_masks_across_reader_and_scoring(step, center, a, b):
    rec, row, _ = example(step, (center, a, b))
    plot = make_plot(rec, [row])
    t = plot.targets
    counters = Counter()
    visibility_stats(t, counters)
    pair = not (center or a or b)
    single = not center and a != b
    ends = [not (center or a), not (center or b)]
    area = pair and not step
    assert not ({"covered", "occluded"} & t.keys())
    assert t["hidden"].tolist() == [[center, a, b]]
    np.testing.assert_allclose(t["boundaries"], [[[.205, .62], [.495, .48]]])
    assert t["ignored"].item() == center
    assert t["present"].item() == (not center)
    assert t["boundary_valid"].item() == pair
    assert t["area_valid"].item() == area
    assert t["endpoint_valid"].tolist() == [ends]
    assert counters["single_boundaries"] == single
    answers = detections(plot)  # reversed endpoint order
    result, = calibrate([plot], answers)
    if center:
        assert result is None
    else:
        assert len(result["boundary_C"] or ()) == (2 if pair else int(single))
        assert (result["dH"] is not None) == area
    scores = evaluate([plot], [answers], .5)
    assert scores["present"] == (not center)
    assert scores["ignored_predictions"] == center
    assert scores["boundaries"] == scores["boundary_correct"] == pair
    assert scores["single_boundaries"] == scores["single_boundary_correct"] == single
    assert scores["areas"] == scores["dH_measured"] == area


def test_missing_endpoint_never_turns_into_a_zero_target():
    rec, row, refs = example(False, (False, True, False))
    refs["start"].update(xy_px=None, inside_box=None, inside_image=None, in_recording=False, covered=None)
    for key in ("x", "y", "inside_box", "inside_image", "covered"):
        row["start_" + key] = None
    t = make_plot(rec, [row]).targets
    assert t["known"].tolist() == [[True, False, True]]
    assert t["endpoint_valid"].tolist() == [[False, True]]
    assert t["boundary_valid"].item() == t["area_valid"].item() == 0


def test_inconsistent_visibility_is_rejected():
    rec, row, refs = example(False, (False, False, True))
    with pytest.raises(ValueError, match="visibility"):
        make_plot(rec, [dict(row, peak_hidden=True)])
    refs["peak"]["in_break"] = 1
    with pytest.raises(ValueError, match="visibility"):
        make_plot(rec, [row])
    rec["image"].pop("visibility")
    with pytest.raises(ValueError, match="visibility"):
        make_plot(rec, [row])
