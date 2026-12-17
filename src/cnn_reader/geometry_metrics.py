"""PointNet evaluation with one-to-one center matches and separate per-line calibration."""
from collections import Counter, defaultdict

import numpy as np

from .common import MAP_H, MAP_W, boundary_error
from .geometry_reader import (CELL_LIMIT, calibrate, center_candidates, check_map_scale,
                              ignored_predictions, ignored_zone, single_boundary_match)
from .models import group_by_tags, match_centers

GRID = np.arange(1, 20) / 20


def _xy(fields):
    return np.column_stack((fields["event_frac"], fields["point_y"]))


def _scores(prediction):
    scores = prediction["score"]
    if scores.ndim != 1 or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid detection scores")
    if prediction["plot"].shape != scores.shape or prediction["plot"].any():
        raise ValueError("Expected a single image with local plot indices equal to zero")
    return scores


def select_threshold(plots, predictions):
    """Lowest validation threshold maximizing pooled center F1, from 0.05 to 0.95 inclusive."""
    present = 0
    predicted = np.zeros(len(GRID), dtype=np.int64)
    matched = np.zeros_like(predicted)
    for plot, p in zip(plots, predictions, strict=True):
        scores = _scores(p)
        # Compare in the score dtype, just like scores >= float(threshold) in evaluate.
        grid = GRID.astype(np.result_type(scores, np.float32), copy=False)
        xy = _xy(p)
        hidden = ignored_zone(plot.targets, xy)
        # Hidden-zone detections are free unless assigned to a visible event below.
        outside = np.sort(scores[~hidden])
        predicted += len(outside) - np.searchsorted(outside, grid)
        events = _xy(plot.targets)[plot.targets["present"] > 0]
        present += len(events)
        if not len(events) or not len(scores):
            continue
        order = center_candidates(events, xy)
        first = np.searchsorted(np.sort(scores[order]), grid)
        for start in np.unique(first):
            if start < len(order):
                same = first == start
                candidates = order[scores[order] >= grid[same][0]]
                hits, j = match_centers(events, xy[candidates])
                matched[same] += len(hits)
                predicted[same] += hidden[candidates[j]].sum()
    f1 = 2 * matched / np.maximum(1, present + predicted)
    return float(GRID[f1.argmax()])


def _grouping(counts, curves, on, kept, i, j):
    """Cluster all detections. Check curve membership for unordered pairs of matched events."""
    if not on.any() or not len(kept["plot"]):
        # With one side empty the only correct grouping is two empty sets.
        empty = int(not on.any() and not len(kept["plot"]))
        counts["curves_right"] += empty
        counts["grouped_right"] += empty
        return
    group = group_by_tags(kept["plot"], kept["tag"])
    a, b = np.triu_indices(len(i), k=1)
    agree = (curves[i[a]] == curves[i[b]]) == (group[j[a]] == group[j[b]])
    counts["pairs_total"] += len(agree)
    counts["pairs_right"] += int(agree.sum())
    counts["grouped_right"] += int(on.sum() == len(group) == len(i) and agree.all())
    counts["curves_right"] += len(np.unique(curves[on])) == len(np.unique(group))


def _measure(plot, kept, counts, errors, area_baseline, map_scale, by_type):
    t = plot.targets
    on = t["present"] > 0
    step = t["is_step"] > 0
    boundary = on & (t["boundary_valid"] > 0)
    single = None
    if "endpoint_valid" in t:
        single = on & (t["endpoint_valid"].sum(axis=1) == 1)
        counts["single_boundaries"] += int(single.sum())
    area = on & ~step & (t["area_valid"] > 0)
    for row in np.flatnonzero(area):
        heat = plot.truth[row]["dH"]
        if heat is None or not np.isfinite(heat) or heat <= 0:
            raise ValueError(f"{plot.path}: invalid enthalpy for a positive peak area")
    answers = calibrate((plot,), kept, map_scale=map_scale)
    skipped = ignored_predictions(plot, kept, answers, map_scale=map_scale)
    counts["ignored_anchors"] += int(np.count_nonzero(t.get("ignored", False)))
    counts["ignored_predictions"] += int(skipped.sum())
    if skipped.any():
        kept = {k: v[~skipped] for k, v in kept.items()}
        answers = [a for a, skip in zip(answers, skipped, strict=True) if not skip]
    j = np.array([q for q, answer in enumerate(answers) if answer is not None], dtype=int)
    i = np.array([answers[q]["event_row"] for q in j], dtype=int)
    n = int(on.sum())
    counts.update(plots=1, events=len(plot.truth), empty_plots=int(not plot.truth), present=n,
                  peaks=int((on & ~step).sum()), steps=int((on & step).sum()),
                  boundaries=int(boundary.sum()), areas=int(area.sum()),
                  predicted=len(answers), matched=len(i), count_right=int(n == len(answers)))
    _grouping(counts, t["curve"], on, kept, i, j)

    have_pair = boundary[i]
    truth = t["boundaries"][i[have_pair]]
    pair = kept["boundaries"][j[have_pair]]
    centers = _xy(kept)[j[have_pair]]
    errors["boundary"].extend(map_scale * boundary_error(truth, pair))
    errors["boundary_baseline"].extend(map_scale * boundary_error(truth, np.repeat(centers[:, None], 2, axis=1)))
    if by_type:
        # Record the reference type in the same order as the errors, after matching all centers.
        for key, eligible in (("boundary", boundary), ("single_boundary", single)):
            if eligible is not None:
                counts[key, False] += int((eligible & ~step).sum())
                counts[key, True] += int((eligible & step).sum())
                errors[key + "_is_step"].extend(step[i[eligible[i]]])

    for row, q in zip(i, j, strict=True):
        target, answer = plot.truth[row], answers[q]
        counts["type_correct"] += int(target["type_id"] == answer["type_id"])
        key = "tg_C" if step[row] else "peak_C"
        delta = abs(answer["center_C"] - target[key])
        errors["center"].append(delta)
        errors["tg" if step[row] else "peak_C"].append(delta)
        if single is not None and single[row]:
            ref, point = single_boundary_match(t, row, kept["boundaries"][q])
            errors["single_boundary"].append(map_scale * (np.abs(point - ref) * [MAP_W, MAP_H]).max())
        if area[row]:
            counts["areas_matched"] += 1
            if answer["dH"] is None:  # Peak classified as Tg. No heat value is reported.
                continue
            heat = target["dH"]
            errors["dH"].append(100 * abs(answer["dH"] - heat) / heat)
            if area_baseline is not None:
                baseline = plot.oracle[row].enthalpy(area_baseline)
                errors["dH_baseline"].append(100 * abs(baseline - heat) / heat)


def _rate(n, total):
    return n / total if total else None


def evaluate(plots, predictions, threshold, area_baseline=None, *, map_scale=1, boundary_groups=None):
    """Score present anchors. Misses fail all applicable tests. Errors require a matched value.

    Unmatched predictions inside a hidden anchor's gate do not count as false positives.
    map_scale=1 uses a common 160 x 96 gate. map_scale=2 scores in 320 x 192 cells.
    Both boundary points must fit within one map cell under the same permutation.
    Single visible boundaries use the same gate after assignment by Smooth L1.
    Boundary error is the worst coordinate error in that pairing, in cells. The baseline
    puts both points at the detected center. The optional training median area_frac is
    converted on the same line and only when the model reports a peak. Undefined rates
    and errors are None. As in the direct reader, F1 is zero for no targets or detections.
    Pass an empty dict as boundary_groups to collect outcomes by reference type.
    """
    check_map_scale(map_scale)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid score threshold")
    if area_baseline is not None and not (np.isfinite(area_baseline) and area_baseline > 0):
        raise ValueError("Expected a positive training median of image area fractions")
    counts, errors = Counter(), defaultdict(list)
    for plot, p in zip(plots, predictions, strict=True):
        keep = _scores(p) >= float(threshold)
        kept = {key: values[keep] for key, values in p.items()}
        if not all(np.isfinite(v).all() for v in kept.values()):
            raise ValueError(f"{plot.path}: non-finite detection")
        _measure(plot, kept, counts, errors, area_baseline, map_scale, boundary_groups is not None)

    out = {k: counts[k] for k in (
        "plots", "empty_plots", "events", "present", "peaks", "steps", "boundaries", "areas",
        "predicted", "matched", "ignored_anchors", "ignored_predictions", "areas_matched",
        "count_right", "curves_right", "grouped_right",
        "pairs_total", "pairs_right", "type_correct")}
    out.update(f1=2 * counts["matched"] / max(1, counts["predicted"] + counts["present"]),
               precision=_rate(counts["matched"], counts["predicted"]),
               recall=_rate(counts["matched"], counts["present"]),
               count=_rate(counts["count_right"], counts["plots"]),
               curves=_rate(counts["curves_right"], counts["plots"]),
               grouped=_rate(counts["grouped_right"], counts["plots"]),
               pairs=_rate(counts["pairs_right"], counts["pairs_total"]),
               type=_rate(counts["type_correct"], counts["present"]))
    metrics = (("center", "present", 2), ("peak_C", "peaks", 2), ("tg", "steps", 2),
               ("boundary", "boundaries", CELL_LIMIT), ("boundary_baseline", "boundaries", CELL_LIMIT),
               ("dH", "areas", 10), ("dH_baseline", "areas", 10))
    if "single_boundaries" in counts:
        out["single_boundaries"] = counts["single_boundaries"]
        metrics += (("single_boundary", "single_boundaries", CELL_LIMIT),)
    for key, denominator, limit in metrics:
        e = np.asarray(errors[key])
        if not np.isfinite(e).all():
            raise ValueError(f"Non-finite {key} error")
        heat = key.startswith("dH")
        statistic = "medape" if heat else "mae_cells" if "boundary" in key else "mae"
        out[key + "_" + statistic] = float(np.median(e) if heat else e.mean()) if len(e) else None
        out[key + "_measured"] = len(e)
        passed = e <= limit
        correct = int(passed.sum())
        if boundary_groups is not None and key in ("boundary", "single_boundary"):
            is_step = np.asarray(errors[key + "_is_step"], dtype=bool)
            groups = {}
            for step, name in ((False, "peak"), (True, "tg")):
                total = counts[key, step]
                hits = passed[is_step == step]
                groups[name] = dict(total=total, missed=total - len(hits), outside=int((~hits).sum()),
                                    correct=int(hits.sum()))
            boundary_groups[key + "_groups"] = groups
        if key == "dH_baseline" and area_baseline is None:
            out[key + "_correct"] = out[key + "_pass"] = None
        else:
            out[key + "_correct"] = correct
            out[key + "_pass"] = _rate(correct, counts[denominator])
    return out
