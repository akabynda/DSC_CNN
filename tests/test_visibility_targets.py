"""Masks preserve coordinates, support partial supervision and reject contradictory visibility."""
from collections import Counter

import numpy as np
import pytest

from cnn_reader.dataset_audit import visibility_stats
from cnn_reader.geometry import make_plot
from cnn_reader.report import overlay
from .test_geometry import example
from .test_geometry_metrics import detections


def labelled(step=False, covered_by=None, *, uniform=False, gap=None):
    record, row = example(step=step)
    record["image"]["uniform"] = uniform
    points = record["curves"][0]["events"][0]["reference"]["points"]
    for name, point in points.items():
        point.update(in_recording=True, in_break=name == gap, hidden=uniform or name in (gap, covered_by),
                     occluded=name == covered_by)
        for flag in ("hidden", "occluded"):
            row[name + "_" + flag] = str(point[flag])
    return record, row, points


@pytest.mark.parametrize("step,center", [(False, "peak"), (True, "tg")])
@pytest.mark.parametrize("reason", ["visible", "center", "start", "end", "gap", "uniform"])
def test_hidden_coordinates_and_ignored_predictions(step, center, reason):
    opaque = center if reason == "center" else reason if reason in ("start", "end") else None
    record, row, _ = labelled(step, opaque, uniform=reason == "uniform", gap=center if reason == "gap" else None)
    plot = make_plot(record, [row])
    t = plot.targets
    counts = Counter()
    visibility_stats(t, counts)
    skipped = reason in ("center", "gap", "uniform")
    assert t["event_frac"].item() == .35 and np.allclose(t["boundaries"], [[[.205, .62], [.495, .48]]])
    assert t["present"].item() == (not skipped)
    assert t["ignored"].item() == counts["ignored_anchors"] == skipped
    assert t["boundary_valid"].item() == (reason == "visible")
    assert t["area_valid"].item() == (reason == "visible" and not step)
    assert plot.truth[0]["area_frac"] == (None if step else .0068)
    assert counts["original_anchors"] == counts["original_pairs"] == 1
    assert counts["lost_anchor_pairs"] == skipped
    assert counts["lost_endpoint_pairs"] == (reason in ("start", "end"))
    assert counts["occluded_anchors"] == (reason == "center")
    assert counts["occluded_endpoints"] == (reason in ("start", "end"))
    view = overlay(plot, detections(plot))
    assert len(view["hidden"]) == (3 if reason == "uniform" else int(reason != "visible"))
    assert sum(p[3] for p in view["hidden"]) == (opaque is not None)
    assert view["skipped"] == ([[.35, .45]] if skipped else [])
    assert not view["extra"] and not view["missed"]
    if not skipped:
        assert len(view["matched"][0][0]) == (3 if reason == "visible" else 1)


def test_legacy_covered_is_not_an_opacity_test():
    record, row = example()
    legacy = make_plot(record, [row]).targets
    assert legacy["covered"][0, 2] and not legacy["visibility_known"].any()
    assert legacy["boundary_valid"].item() == legacy["area_valid"].item() == 1
    record, row, points = labelled()
    points["peak"]["covered"] = row["peak_covered"] = True
    targets = make_plot(record, [row]).targets
    counts = Counter()
    visibility_stats(targets, counts)
    assert counts["visible_under_cover"] == 1
    targets["ignored"][0] = 1
    with pytest.raises(ValueError, match="disagrees"):
        visibility_stats(targets, counts)


@pytest.mark.parametrize("malformed", ["csv", "missing", "inconsistent", "no_json"])
def test_malformed_visibility_fails_closed(malformed):
    record, row, points = labelled(covered_by="end")
    if malformed == "csv":
        row["start_hidden"] = True
    elif malformed == "missing":
        del points["peak"]["occluded"]
    elif malformed == "inconsistent":
        points["end"]["hidden"] = row["end_hidden"] = False
    else:
        for point in points.values():
            del point["hidden"], point["occluded"]
    with pytest.raises(ValueError, match="visibility"):
        make_plot(record, [row])
