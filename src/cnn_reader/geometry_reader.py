"""PointNet batches and post-detection calibration for plots with multiple axes."""
import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .common import MAP_H, MAP_W, load_rgb
from .geometry import iter_plots, pad_targets
from .models import LOG_AREA_CENTER, X_SCALE, Y_SCALE, match_centers

# The same allowance for a rounded float32 coordinate as models.match_centers.
CELL_LIMIT = 1 + np.finfo(np.float32).eps * max(MAP_W, MAP_H)


def batches(folder, batch_size, *, allow_missing_area=False):
    """Stream images, loss targets and separate evaluation metadata, in generator order."""
    data = iter_plots(folder, allow_missing_area=allow_missing_area)
    for plots in batched(data, batch_size):
        images = np.stack([load_rgb(Path(folder) / p.path, 4 * MAP_H, 4 * MAP_W, sha256=p.digest)
                           for p in plots])
        labels = {key: torch.from_numpy(a) for key, a in pad_targets(plots).items()}
        yield {"image": torch.from_numpy(images)}, labels, plots


def check_map_scale(map_scale):
    if map_scale not in (1, 2):
        raise ValueError("Expected map_scale 1 or 2")


def center_candidates(events, xy):
    """Keep possible matches in a fixed spatial order, independent of score and input order."""
    if not len(events) or not len(xy):
        return np.empty(0, dtype=int)
    tree = cKDTree(events * [MAP_W, MAP_H])
    # Two cells safely enclose the one-cell gate with the float32 allowance.
    near = np.flatnonzero(tree.query_ball_point(xy * [MAP_W, MAP_H], 2, p=np.inf, return_length=True))
    return near[np.lexsort((xy[near, 1], xy[near, 0]))]


def ignored_zone(targets, xy, *, map_scale=1):
    """Predictions inside any hidden center's gate, before protecting visible matches."""
    check_map_scale(map_scale)
    ignored = targets.get("ignored")
    if ignored is None:
        return np.zeros(len(xy), dtype=bool)
    on = targets["present"] > 0
    if (ignored.shape != on.shape or ((ignored != 0) & (ignored != 1)).any()
            or ((ignored > 0) & on).any()):
        raise ValueError("Invalid or overlapping ignored anchors")
    centers = np.column_stack((targets["event_frac"], targets["point_y"]))[ignored > 0]
    if not np.isfinite(centers).all():
        raise ValueError("Non-finite ignored anchor")
    distance = np.abs(centers[:, None] - xy[None]) * [MAP_W * map_scale, MAP_H * map_scale]
    return (distance <= CELL_LIMIT).all(axis=2).any(axis=0)


def ignored_predictions(plot, detections, answers, *, map_scale=1):
    """Mask every unmatched detection in a hidden center's gate on one plot."""
    if len(answers) != len(detections["plot"]) or detections["plot"].any():
        raise ValueError("Expected calibration for a single plot")
    xy = np.column_stack((detections["event_frac"], detections["point_y"]))
    inside = ignored_zone(plot.targets, xy, map_scale=map_scale)
    return inside & np.array([answer is None for answer in answers], dtype=bool)


def single_prediction_index(pair, target):
    """Match one visible point in image fractions by mean Smooth L1, breaking ties by X then Y."""
    pair, target = np.asarray(pair), np.asarray(target)
    if pair.shape != (2, 2) or target.shape != (2,):
        raise ValueError("Expected two predicted points and one visible target")
    if not np.isfinite(pair).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite boundary point")
    scale = np.array([X_SCALE, Y_SCALE], dtype=np.result_type(pair, target, np.float32))
    delta = np.abs(pair * scale - target * scale)
    cost = np.where(delta < 1, 0.5 * delta**2, delta - 0.5).mean(axis=1)
    return int(np.lexsort((pair[:, 1], pair[:, 0], cost))[0])


def single_boundary_match(targets, row, pair):
    """Return the sole visible reference point and the prediction assigned to it."""
    target, = targets["boundaries"][row, targets["endpoint_valid"][row]]
    return target, pair[single_prediction_index(pair, target)]


def calibrate(plots, detections, *, map_scale=1):
    """Join NumPy find_points results to ideal line metadata by anchor position alone.

    The result has one entry per detection. None denotes an unmatched detection, including
    any hidden-center responses that ignored_predictions removes from evaluation.
    event_row indexes plot.truth, which also holds the event's original per-curve index.
    Reference masks suppress unavailable physical answers after matching. For one visible
    boundary, boundary_C contains just its matched temperature. Raw detections are unchanged
    and have no access to those masks.
    """
    check_map_scale(map_scale)
    result = [None] * len(detections["plot"])
    xy = np.column_stack((detections["event_frac"], detections["point_y"]))
    for b, plot in enumerate(plots):
        t = plot.targets
        present = np.flatnonzero(t["present"])
        answers = np.flatnonzero(detections["plot"] == b)
        centers = np.column_stack((t["event_frac"], t["point_y"]))
        events = centers[present] * map_scale
        if np.any(t.get("ignored", False)):
            # With overlapping gates, resolving a distance tie differently can change F1.
            # Match the validation search's candidate ordering on plots with hidden points.
            answers = answers[center_candidates(events, xy[answers] * map_scale)]
        true, pred = match_centers(events, xy[answers] * map_scale)
        for i, j in zip(present[true], answers[pred], strict=True):
            o = plot.oracle[i]
            step = detections["is_step"][j] > 0
            bounds = heat = None
            if t["boundary_valid"][i]:
                bounds = tuple(o.temperature(*p) for p in detections["boundaries"][j])
            elif "endpoint_valid" in t and t["endpoint_valid"][i].any():
                _, point = single_boundary_match(t, i, detections["boundaries"][j])
                bounds = (o.temperature(*point),)
            if not step and t["area_valid"][i]:
                heat = o.enthalpy(10.0 ** (float(detections["log_area"][j]) + LOG_AREA_CENTER))
            result[j] = dict(seed=plot.seed, event_row=int(i),
                             type_id=o.type_id(step, detections["visual_up"][j] > 0),
                             center_C=o.temperature(*xy[j]), boundary_C=bounds, dH=heat)
    return result


def audit(folder, *, allow_missing_area=False):
    """Round-trip generator geometry through each calibration without predictions or model inputs."""
    plots = events = anchors = pairs = areas = empty = 0
    temp_error = heat_error = 0.0
    for plot in iter_plots(folder, allow_missing_area=allow_missing_area):
        plots += 1
        events += len(plot.truth)
        empty += not plot.truth
        t = plot.targets
        anchors += int(t["present"].sum())
        pairs += int((t["present"] * t["boundary_valid"]).sum())
        for i, (o, row) in enumerate(zip(plot.oracle, plot.truth, strict=True)):
            if o.type_id(t["is_step"][i], t["visual_up"][i]) != row["type_id"]:
                raise ValueError(f"{plot.path} event {i}: inconsistent type")
            anchor = (t["event_frac"][i], t["point_y"][i])
            names = ("tg_C" if t["is_step"][i] else "peak_C", "start_C", "end_C")
            for name, xy, known in zip(names, (anchor, *t["boundaries"][i]), t["known"][i], strict=True):
                if known:
                    delta = abs(o.temperature(*xy) - row[name])
                    # Interpolating on the affine box should only introduce float64 roundoff.
                    if not delta <= 1e-7:
                        raise ValueError(f"{plot.path} event {i}: {name} differs by {delta} K")
                    temp_error = max(temp_error, delta)
            if t["area_valid"][i]:
                areas += 1
                delta = abs(o.enthalpy(t["area_frac"][i]) - row["dH"])
                if not delta <= 1e-8 * max(1, abs(row["dH"])):
                    raise ValueError(f"{plot.path} event {i}: enthalpy differs by {delta} J/g")
                heat_error = max(heat_error, delta)
    return dict(plots=plots, empty_plots=empty, events=events, anchors=anchors, pairs=pairs, areas=areas,
                max_temperature_error_K=temp_error, max_enthalpy_error_J_g=heat_error if areas else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check dscgen coordinates, areas and per-event calibration")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--allow-missing-area", action="store_true", help="Inspect plots generated without area fields")
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, allow_missing_area=args.allow_missing_area), indent=2))
