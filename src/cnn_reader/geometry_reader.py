"""PointNet batches and post-detection calibration for plots with multiple axes."""
import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from .common import MAP_H, MAP_W, load_rgb
from .geometry import iter_plots, pad_targets
from .models import LOG_AREA_CENTER, match_centers


def batches(folder, batch_size, *, allow_missing_area=False):
    """Stream images, loss targets and separate evaluation metadata, in generator order."""
    data = iter_plots(folder, allow_missing_area=allow_missing_area)
    for plots in batched(data, batch_size):
        images = np.stack([load_rgb(Path(folder) / p.path, 4 * MAP_H, 4 * MAP_W, sha256=p.digest)
                           for p in plots])
        labels = {key: torch.from_numpy(a) for key, a in pad_targets(plots).items()}
        yield {"image": torch.from_numpy(images)}, labels, plots


def calibrate(plots, detections):
    """Join NumPy find_points results to ideal line metadata by anchor position alone.

    The result has one entry per detection. None denotes a false positive with no calibration.
    event_row indexes plot.truth, which also holds the event's original per-curve index.
    """
    result = [None] * len(detections["plot"])
    xy = np.column_stack((detections["event_frac"], detections["point_y"]))
    for b, plot in enumerate(plots):
        t = plot.targets
        present = np.flatnonzero(t["present"])
        answers = np.flatnonzero(detections["plot"] == b)
        centers = np.column_stack((t["event_frac"], t["point_y"]))
        true, pred = match_centers(centers[present], xy[answers])
        for i, j in zip(present[true], answers[pred], strict=True):
            o = plot.oracle[i]
            step = detections["is_step"][j] > 0
            result[j] = dict(seed=plot.seed, event_row=int(i),
                             type_id=o.type_id(step, detections["visual_up"][j] > 0),
                             center_C=o.temperature(*xy[j]),
                             boundary_C=tuple(o.temperature(*p) for p in detections["boundaries"][j]),
                             dH=None if step else o.enthalpy(10.0 ** (float(detections["log_area"][j]) + LOG_AREA_CENTER)))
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
