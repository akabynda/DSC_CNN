"""Image-only PointNet experiment predicting temperatures and enthalpy at detected events."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import MAP_H, MAP_W, TYPES, rgb_pixels
from .models import MIN_SCORE, X_SCALE, Y_SCALE, PointNet, focal_loss, huber, match_centers, point_cells, point_heat

# Only a prediction has an event score and enthalpy observability probability.
X, Y, KIND, CENTER, A, B, HEAT, SCORE, HEAT_PROB = range(9)
STEP = TYPES.index("glass_transition")


@dataclass
class Plot:
    seed: int
    path: Path
    digest: str
    events: np.ndarray


def legible_masses(panel):
    """Conservative pilot rule. Line width alone may be indistinguishable after resizing."""
    curves = panel["curves"]
    if "mg" not in panel["title"]:
        return set()
    if len({c["mass_mg"] for c in curves}) == 1:
        return {c["index"] for c in curves}
    if not panel["layout"].get("legend"):
        return set()
    signatures = []
    for i, curve in enumerate(curves):
        style = [curve["color"]]
        for key, prop in (("curve-dash", "line"), ("markers", "shape"), ("markers", "fill")):
            mutation = panel["mutators"].get(key, {})
            style.append(mutation[prop][i] if mutation.get("applied") else None)
        signatures.append(style)
    labels = [c["label"] for c in curves]
    return {curve["index"] for curve, style in zip(curves, signatures)
            if curve["label"] and labels.count(curve["label"]) == 1
            and len({c["mass_mg"] for c, s in zip(curves, signatures) if s == style}) == 1}


def read_plots(folder, require_hidden=False):
    """Keep images without events. Split by whole plots in seed order."""
    records = {}
    hashes = set()
    with (folder / "plots.jsonl").open(encoding="utf-8") as src:
        for line in src:
            p = json.loads(line)
            seed, digest = p["seed"], p["image"]["sha256"]
            if seed in records or digest in hashes:
                raise ValueError(f"Duplicate plot or image at seed {seed}")
            hashes.add(digest)
            calibration = {}
            for panel in [p, *p.get("panels", [])]:
                calibration[panel.get("panel", 0)] = ("K/min" in panel["title"], legible_masses(panel))
            records[seed] = (p["path"], digest, [], calibration)
    with (folder / "labels.csv").open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            path, _, events, calibration = records[int(row["seed"])]
            if path != row["path"]:
                raise ValueError(f"Image and label path disagree for {path}")
            if require_hidden and row.get("y_numbers_shown") != "0":
                raise ValueError(f"Expected hidden y-axis numbers at {path}")
            kind = TYPES.index(row["event"])
            name = "tg" if kind == STEP else "peak"
            x = float(row[name + "_x"]) / float(row["img_W"])
            y = 1 - float(row[name + "_y"]) / float(row["img_H"])
            values = [x, y, kind, float(row[name + "_C"]), float(row["start_C"]), float(row["end_C"])]
            rate, masses = calibration[int(row["panel"])]
            observable = (kind != STEP and rate and row.get("y_numbers_shown") != "0"
                          and row.get("y_label_shows", "") in ("", "name and unit")
                          and (row["y_unit"] in ("W/g", "mW/mg")
                               or (row["y_unit"] == "mW" and int(row["curve"]) in masses)))
            heat = float(row["dH"]) if observable else np.nan
            if not np.isfinite(values).all() or (observable and not (0 < heat < np.inf)):
                raise ValueError(f"Invalid event at {path}")
            if not (0 <= x < 1 and 0 < y <= 1):
                raise ValueError(f"Anchor outside {path}")
            events.append(values + [heat])
    return [Plot(seed, folder / path, digest, np.asarray(rows, dtype=float).reshape(-1, SCORE))
            for seed, (path, digest, rows, _) in sorted(records.items())]


def pixels(plot):
    return rgb_pixels(plot.path, 4 * MAP_H, 4 * MAP_W, sha256=plot.digest)


@dataclass(frozen=True)
class Scale:
    temperature: float
    temperature_sd: float
    log_heat: float
    log_heat_sd: float

    @classmethod
    def fit(cls, train):
        events = np.concatenate(train)
        t = events[:, CENTER]
        h = np.log(events[np.isfinite(events[:, HEAT]), HEAT])
        if not len(h):
            raise ValueError("Direct training needs peaks to learn enthalpy")
        # A constant target can still be learned on a tiny overfit example.
        return cls(float(t.mean()), float(t.std()) or 1.0, float(h.mean()), float(h.std()) or 1.0)


def targets(plots, scale):
    """Masked padding even when the entire batch has no events. All features here are supervision."""
    n = max(1, max(map(len, plots)))
    raw = np.zeros((len(plots), n, SCORE), dtype=np.float32)
    present = np.zeros((len(plots), n), dtype=np.float32)
    for i, events in enumerate(plots):
        raw[i, :len(events)] = events
        present[i, :len(events)] = 1
    peak = (present > 0) & (raw[:, :, KIND] != STEP)
    available = peak & np.isfinite(raw[:, :, HEAT])
    heat = np.zeros_like(present)
    heat[available] = (np.log(raw[:, :, HEAT][available]) - scale.log_heat) / scale.log_heat_sd
    return {k: torch.from_numpy(v) for k, v in {
        "present": present, "event_frac": raw[:, :, X], "point_y": raw[:, :, Y],
        "kind": raw[:, :, KIND].astype(np.int64), "peak": peak, "heat": heat, "available": available,
        "temp": (raw[:, :, CENTER:B + 1] - scale.temperature) / scale.temperature_sd}.items()}


class DirectNet(PointNet):
    """Channels 3–5 are class logits, 6–8 temperatures, 9 log enthalpy and 10 its observability logit."""

    def __init__(self):
        super().__init__(tag=1)

    def forward(self, image):
        return super().forward({"image": image})["map"]


def direct_loss(output, truth):
    m = output.float()
    h, w = m.shape[-2:]
    row, col = point_cells(truth, h, w)
    values = m[torch.arange(len(m), device=m.device)[:, None], :, row, col]
    x = (col + 0.5 + values[..., 1]) / w
    y = 1 - (row + 0.5 + values[..., 2]) / h
    present = truth["present"]
    kind = F.cross_entropy(values[..., 3:6].transpose(1, 2), truth["kind"], reduction="none")
    temp = truth["temp"]
    pair, ref = values[..., 7:9], temp[..., 1:]
    direct = F.smooth_l1_loss(pair, ref, reduction="none").mean(-1)
    reverse = F.smooth_l1_loss(pair, ref.flip(-1), reduction="none").mean(-1)
    n = present.sum().clamp(min=1)
    measurable = F.binary_cross_entropy_with_logits(values[..., 10], truth["available"].float(), reduction="none")
    terms = {"heatmap": focal_loss(m[:, 0], point_heat(row, col, present, h, w)),
             "x": huber(x, truth["event_frac"], X_SCALE, present),
             "y": huber(y, truth["point_y"], Y_SCALE, present),
             "type": (kind * present).sum() / n,
             "center": huber(values[..., 6], temp[..., 0], 1, present),
             "pair": (torch.minimum(direct, reverse) * present).sum() / n,
             "available": (measurable * truth["peak"]).sum() / truth["peak"].sum().clamp(min=1),
             "dH": huber(values[..., 9], truth["heat"], 1, truth["available"])}
    return sum(terms.values()), terms


def predict(output, scale, threshold=MIN_SCORE):
    """Decode local maxima using only model outputs and normalization learned from training images."""
    m = output.detach().float()
    h, w = m.shape[-2:]
    score = m[:, 0].sigmoid()
    maxima = F.max_pool2d(score[:, None], 3, stride=1, padding=1)[:, 0] == score
    plot, row, col = torch.nonzero(maxima & (score >= threshold), as_tuple=True)
    values = m[plot, :, row, col]
    kind = values[:, 3:6].argmax(1)
    center, a, b = (values[:, 6:9] * scale.temperature_sd + scale.temperature).unbind(1)
    probability = values[:, 10].sigmoid()
    heat = (values[:, 9] * scale.log_heat_sd + scale.log_heat).exp()
    if not torch.isfinite(values).all() or not (torch.isfinite(heat) & (heat > 0)).all():
        raise FloatingPointError("Invalid physical reading before masking enthalpy")
    heat = heat.masked_fill((kind == STEP) | (probability < 0.5), torch.nan)
    answers = torch.stack([(col + 0.5 + values[:, 1]) / w, 1 - (row + 0.5 + values[:, 2]) / h,
                           kind, center, a, b, heat, score[plot, row, col], probability], dim=1).cpu().numpy()
    group = plot.cpu().numpy()
    return [answers[group == i] for i in range(len(m))]


def reading(row):
    """A serializable event prediction with explicit abstention on unobservable enthalpy."""
    return dict(x_frac=float(row[X]), y_frac_bottom=float(row[Y]), score=float(row[SCORE]),
                event=TYPES[int(row[KIND])], center_C=float(row[CENTER]), boundaries_C=[float(row[A]), float(row[B])],
                dH_J_g=float(row[HEAT]) if np.isfinite(row[HEAT]) else None,
                dH_probability=float(row[HEAT_PROB]) if row[KIND] != STEP else None)


def median_prediction(train):
    """Constant physical outputs for comparison at exactly the model's detections."""
    rows = np.concatenate(train)
    center = np.median(rows[:, CENTER])
    # Sorting here only aligns the slots for computing a training median.
    a, b = np.median(np.sort(rows[:, [A, B]], axis=1), axis=0)
    heat = np.nanmedian(rows[:, HEAT])
    return np.array([center, a, b, heat])


def metrics(truth, predictions, threshold, baseline=None):
    """Event pass rates include misses. MAE and median APE are conditional on having a value."""
    hits, found, exact = [], 0, 0
    reported = plots_reporting = 0
    for events, answers in zip(truth, predictions, strict=True):
        kept = answers[answers[:, SCORE] >= threshold]
        # Also count numbers on false detections and on steps misread as peaks.
        n_heat = int(np.isfinite(kept[:, HEAT]).sum())
        reported += n_heat
        plots_reporting += int(n_heat > 0)
        i, j = match_centers(events, kept)
        hits.append((events[i], kept[j]))
        found += len(kept)
        exact += len(events) == len(kept)
    t = np.concatenate([a for a, _ in hits])
    p = np.concatenate([a for _, a in hits]).astype(float)
    answered = np.isfinite(p[:, HEAT])
    if baseline is not None:
        p[:, CENTER:HEAT + 1] = baseline
        p[~answered, HEAT] = np.nan
    all_events = np.concatenate(truth)
    n = len(all_events)
    peaks = int((all_events[:, KIND] != STEP).sum())
    peak = t[:, KIND] != STEP
    available = np.isfinite(t[:, HEAT])
    hidden = peak & ~available
    right_type = p[:, KIND] == t[:, KIND]
    center = np.abs(p[:, CENTER] - t[:, CENTER])
    pair = np.abs(np.sort(p[:, [A, B]]) - np.sort(t[:, [A, B]])).max(axis=1)
    heat = 100 * np.abs(p[available, HEAT] - t[available, HEAT]) / t[available, HEAT]
    joint = right_type & (center <= 2) & (pair <= 2)
    joint[available] &= heat <= 10
    joint[hidden] &= ~answered[hidden]
    typed_peak = p[:, KIND] != STEP
    available_peak = typed_peak & available
    hidden_peak = typed_peak & hidden
    return dict(plots=len(truth), events=n, peaks=peaks, predicted=found, matched=len(t),
                dH_reported=reported, plots_with_dH=plots_reporting,
                dH_outside_matched_peaks=reported - int((peak & answered).sum()),
                f1=2 * len(t) / max(1, n + found), count=exact / len(truth),
                type_correct=int(right_type.sum()), center_pass=int((center <= 2).sum()),
                visible=int(np.isfinite(all_events[:, HEAT]).sum()),
                visible_matched=int(available.sum()), hidden_matched=int(hidden.sum()),
                visible_as_tg=int((available & ~typed_peak).sum()), hidden_as_tg=int((hidden & ~typed_peak).sum()),
                visible_refusal=float((~answered[available_peak]).mean()) if available_peak.any() else None,
                hidden_refusal=float((~answered[hidden_peak]).mean()) if hidden_peak.any() else None,
                visible_answered=int((available & answered).sum()), hidden_answered=int((hidden & answered).sum()),
                visible_flagged=int((available & (p[:, HEAT_PROB] >= 0.5)).sum()),
                hidden_flagged=int((hidden & (p[:, HEAT_PROB] >= 0.5)).sum()),
                pair_pass=int((pair <= 2).sum()), dH_pass=int((heat <= 10).sum()), all_pass=int(joint.sum()),
                center_mae=float(center.mean()) if len(center) else None,
                dH_medape=float(np.nanmedian(heat)) if np.isfinite(heat).any() else None)
