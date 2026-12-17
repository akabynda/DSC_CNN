"""PointNet evaluation with one-to-one center matches and separate per-line calibration."""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .common import MAP_H, MAP_W, boundary_error
from .geometry_reader import calibrate
from .models import group_by_tags, match_centers

GRID = np.arange(1, 20) / 20
# Same allowance for a rounded float32 coordinate as common.boundary_pass.
CELL_LIMIT = 1 + np.finfo(np.float32).eps * max(MAP_W, MAP_H)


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
        predicted += len(scores) - np.searchsorted(np.sort(scores), grid)
        events = _xy(plot.targets)[plot.targets["present"] > 0]
        present += len(events)
        if not len(events) or not len(scores):
            continue
        # Distant predictions are still false positives. Only pass possible matches to
        # the assignment solver. Two cells safely enclose the one-cell gate with rounding.
        xy = _xy(p)
        tree = cKDTree(events * [MAP_W, MAP_H])
        near = tree.query_ball_point(xy * [MAP_W, MAP_H], 2, p=np.inf, return_length=True) > 0
        order = np.flatnonzero(near)[np.argsort(scores[near])]
        first = np.searchsorted(scores[order], grid)
        for start in np.unique(first):
            if start < len(order):
                hits, _ = match_centers(events, xy[order[start:]])
                matched[first == start] += len(hits)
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


def _measure(plot, kept, counts, errors, area_baseline):
    t = plot.targets
    on = t["present"] > 0
    step = t["is_step"] > 0
    boundary = on & (t["boundary_valid"] > 0)
    area = on & ~step & (t["area_valid"] > 0)
    for row in np.flatnonzero(area):
        heat = plot.truth[row]["dH"]
        if heat is None or not np.isfinite(heat) or heat <= 0:
            raise ValueError(f"{plot.path}: invalid enthalpy for a positive peak area")
    answers = calibrate((plot,), kept)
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
    errors["boundary"].extend(boundary_error(truth, pair))
    errors["boundary_baseline"].extend(boundary_error(truth, np.repeat(centers[:, None], 2, axis=1)))

    for row, q in zip(i, j, strict=True):
        target, answer = plot.truth[row], answers[q]
        counts["type_correct"] += int(target["type_id"] == answer["type_id"])
        key = "tg_C" if step[row] else "peak_C"
        delta = abs(answer["center_C"] - target[key])
        errors["center"].append(delta)
        errors["tg" if step[row] else "peak_C"].append(delta)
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


def evaluate(plots, predictions, threshold, area_baseline=None):
    """Score present anchors. Misses fail all applicable tests. Errors require a matched value.

    Both boundary points must fit within one map cell under the same permutation.
    Boundary error is the worst coordinate error in that pairing, in cells. The baseline
    puts both points at the detected center. The optional training median area_frac is
    converted on the same line and only when the model reports a peak. Undefined rates
    and errors are None. As in the direct reader, F1 is zero for no targets or detections.
    """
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
        _measure(plot, kept, counts, errors, area_baseline)

    out = {k: counts[k] for k in (
        "plots", "empty_plots", "events", "present", "peaks", "steps", "boundaries", "areas",
        "predicted", "matched", "areas_matched", "count_right", "curves_right", "grouped_right",
        "pairs_total", "pairs_right", "type_correct")}
    out.update(f1=2 * counts["matched"] / max(1, counts["predicted"] + counts["present"]),
               precision=_rate(counts["matched"], counts["predicted"]),
               recall=_rate(counts["matched"], counts["present"]),
               count=_rate(counts["count_right"], counts["plots"]),
               curves=_rate(counts["curves_right"], counts["plots"]),
               grouped=_rate(counts["grouped_right"], counts["plots"]),
               pairs=_rate(counts["pairs_right"], counts["pairs_total"]),
               type=_rate(counts["type_correct"], counts["present"]))
    for key, denominator, limit in (("center", "present", 2), ("peak_C", "peaks", 2), ("tg", "steps", 2),
                                    ("boundary", "boundaries", CELL_LIMIT),
                                    ("boundary_baseline", "boundaries", CELL_LIMIT),
                                    ("dH", "areas", 10), ("dH_baseline", "areas", 10)):
        e = np.asarray(errors[key])
        if not np.isfinite(e).all():
            raise ValueError(f"Non-finite {key} error")
        heat = key.startswith("dH")
        statistic = "medape" if heat else "mae_cells" if key.startswith("boundary") else "mae"
        out[key + "_" + statistic] = float(np.median(e) if heat else e.mean()) if len(e) else None
        out[key + "_measured"] = len(e)
        correct = int((e <= limit).sum())
        if key == "dH_baseline" and area_baseline is None:
            out[key + "_correct"] = out[key + "_pass"] = None
        else:
            out[key + "_correct"] = correct
            out[key + "_pass"] = _rate(correct, counts[denominator])
    return out
