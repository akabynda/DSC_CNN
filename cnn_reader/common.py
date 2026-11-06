"""Shared by all image readers: image loading, axes detection, targets and metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPO = ROOT.parent / "dsc-read-bench"
TYPES = ("melting", "crystallization", "glass_transition")
RATE = 1 / 6  # K/s, 10 K/min: written in the title of every plot of this benchmark
ORACLE_COLUMNS = ["x_a", "x_b", "y_a", "y_b", "M", "K0", "m", "rate", "exo_down"]  # what the VLM reads (add_oracle)
MAX_CURVES = 3  # curves on one plot in the multi-curve data, and answers per plot of the reader that handles them
MAX_EVENTS = 3  # events on one curve in the multi-event data


def load_ink(path):
    """Image as 'ink' in 0..1: 1 - min(R, G, B). Black, red and blue curves all give high ink on white."""
    img = Image.open(path).convert("RGB")
    return 1 - np.asarray(img, dtype=np.float32).min(axis=2) / 255


def load_rgb(path, h, w):
    """Image resized to h x w, as ink per color channel in 0..1 (3 x h x w): white is 0, and a curve keeps its color."""
    img = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    return 1 - np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255


def find_axes(ink):
    """Axes box (left, right, top, bottom) in pixels, from the image alone: the long dark spine lines."""
    dark = ink > 0.5
    rows = np.flatnonzero(dark.mean(axis=1) > 0.6)
    cols = np.flatnonzero(dark.mean(axis=0) > 0.6)
    if len(rows) < 2 or len(cols) < 2:
        raise ValueError("no axes box found")
    return cols[0], cols[-1], rows[0], rows[-1]


def resize(a, h, w):
    """Antialiased resize of a float image in 0..1."""
    return np.asarray(Image.fromarray(a).resize((w, h), Image.BILINEAR), dtype=np.float32)


def pad_to(a, h, w):
    """Pad or crop to exactly h x w. Pads at the bottom and at the left, so text keeps its pixel size."""
    a = a[:h, -w:] if a.shape[1] > w else a[:h]
    out = np.zeros((h, w), dtype=np.float32)
    out[:a.shape[0], w - a.shape[1]:] = a
    return out


def crops(ink):
    """The three views of a plot used by the structured reader."""
    left, right, top, bottom = find_axes(ink)
    curve = resize(ink[top + 2:bottom - 1, left + 2:right - 1], 256, 1024)
    # x strip: same column scale as the curve view; rows keep their pixel size
    xstrip = resize(ink[bottom + 1:, left:right + 1], ink.shape[0] - bottom - 1, 1024)
    xstrip = pad_to(xstrip, 88, 1024)
    # y strip: rows on the same scale as the curve view; columns keep their pixel size
    ystrip = resize(ink[top:bottom + 1, :left], 512, left)
    ystrip = pad_to(ystrip, 512, 160)
    return curve, xstrip, ystrip


def add_oracle(d):
    """What a VLM reads off the plot, from the axes the plot was drawn with: tick values, multiplier, units, exo word,
    mass and heating rate. a and b are the first and last labeled ticks, on y counted from the bottom."""
    if d.y_offset_text.dropna().astype(str).ne("").any():
        raise ValueError("a plot has an offset text on its y axis: tick values would differ from what is written")
    d["x_a"] = np.round(np.ceil(d.xlim0 / d.x_step - 1e-9) * d.x_step, 10)
    d["x_b"] = np.round(np.floor(d.xlim1 / d.x_step + 1e-9) * d.x_step, 10)
    d["y_a"] = np.round(np.ceil(d.ylim0 / d.y_step - 1e-9) * d.y_step, 10)
    d["y_b"] = np.round(np.floor(d.ylim1 / d.y_step + 1e-9) * d.y_step, 10)
    d["M"] = 1.0
    d["K0"] = np.where(d.units == "K_Wg", 273.15, 0.0)
    d["m"] = np.where(d.units == "K_Wg", 1.0, d.mass_mg)
    d["rate"] = RATE
    d["exo_down"] = (d.convention == "exo_down").astype(int)
    return d


def add_targets(d):
    """What the reader should find on the plot: positions and area as fractions of the axes box, shape, way up, ticks.
    Needs add_oracle's columns and the right answers."""
    d["type_id"] = d.event.map({t: i for i, t in enumerate(TYPES)})
    d["yspan"] = d.ylim1 - d.ylim0
    d["xspan"] = d.xlim1 - d.xlim0
    for src, dst in (("onset_C", "onset_frac"), ("peak_C", "peak_frac"), ("tg_C", "tg_frac")):
        d[dst] = (d[src] + d.K0 - d.xlim0) / d.xspan
    d["area_frac"] = d.dH * d.rate * d.m / (d.xspan * d.yspan)  # area between curve and baseline; mW = W/g x mg
    d["f_a"], d["f_b"] = (d.x_a - d.xlim0) / d.xspan, (d.x_b - d.xlim0) / d.xspan
    d["g_a"], d["g_b"] = (d.y_a - d.ylim0) / d.yspan, (d.y_b - d.ylim0) / d.yspan
    # On the picture: does the event go up? exo_up plots show exo events going up.
    d["visual_up"] = ((d.event == "crystallization") ^ (d.exo_down == 1)).astype(int)
    d["is_step"] = (d.event == "glass_transition").astype(int)
    return d


def in_image(d):
    """The same labels as fractions of the whole picture instead of the axes box, y still from the bottom.
    common.values needs no change: the two ticks set the scale, whichever rectangle the fractions refer to."""
    d = d.copy()
    for q in ("onset_frac", "peak_frac", "tg_frac", "f_a", "f_b"):
        d[q] = d.ax_left + d[q] * d.ax_w
    for q in ("g_a", "g_b"):
        d[q] = d.ax_bottom + d[q] * d.ax_h
    d["area_frac"] = d.area_frac * d.ax_w * d.ax_h
    return d


def load_labels(split):
    return add_targets(add_oracle(pd.read_csv(DATA / split / "labels.csv")))


def type_from_logic(is_step, visual_up, exo_down):
    """Event type from what the plot shows. Direction follows from the type. Arrays of 0/1, returns type ids."""
    exo = visual_up ^ exo_down
    return np.where(is_step, 2, np.where(exo, 1, 0))


def values(g, oracle):
    """Benchmark values from what a reader found (frame g) and what a VLM read (frame oracle), row by row.

    xspan = (x_b - x_a) / (f_b - f_a), xlim0 = x_a - f_a xspan, yspan = M (y_b - y_a) / (g_b - g_a)
    T = xlim0 + frac xspan - K0, ΔH = area xspan yspan / (rate m)
    Ticks found in the wrong order or at one place give NaN, which counts as a miss.
    """
    o = oracle.reset_index(drop=True)
    g = g.reset_index(drop=True)
    x_gap = (g.f_b - g.f_a).where(g.f_b > g.f_a)
    y_gap = (g.g_b - g.g_a).where(g.g_b > g.g_a)
    xspan = (o.x_b - o.x_a) / x_gap
    xlim0 = o.x_a - g.f_a * xspan
    yspan = o.M * (o.y_b - o.y_a) / y_gap
    return pd.DataFrame({
        "type_id": type_from_logic(g.is_step.to_numpy(dtype=bool), g.visual_up.to_numpy(dtype=bool),
                                   o.exo_down.to_numpy(dtype=bool)),
        "onset_C": xlim0 + g.onset_frac * xspan - o.K0,
        "peak_C": xlim0 + g.peak_frac * xspan - o.K0,
        "tg_C": xlim0 + g.tg_frac * xspan - o.K0,
        "dH": g.area_frac * xspan * yspan / (o.rate * o.m)})


def geometry_errors(truth, pred):
    """Errors of a reader's own outputs: positions in % of the box, area as median |error| in %."""
    t = truth.reset_index(drop=True)
    p = pred.reset_index(drop=True)
    peak = t.is_step == 0
    out = {}
    for q, mask in (("onset_frac", peak), ("peak_frac", peak), ("tg_frac", ~peak), ("f_a", None), ("f_b", None),
                    ("g_a", None), ("g_b", None)):
        e = (p[q] - t[q]).abs() if mask is None else (p[q] - t[q])[mask].abs()
        out[q + "_mae_pct"] = float(100 * e.mean())
        out[q + "_max_pct"] = float(100 * e.max())
    out["area_medape"] = float((100 * (p.area_frac - t.area_frac) / t.area_frac)[peak].abs().median())
    out["shape_acc"] = float((p.is_step.astype(int) == t.is_step).mean())
    out["way_up_acc"] = float((p.visual_up.astype(int) == t.visual_up)[peak].mean())
    return out


def metrics(truth, pred):
    """Benchmark pass rates (SPEC.md part 5) on a labels frame and a frame with
    type_id, onset_C, peak_C, dH, tg_C predictions."""
    t = truth.reset_index(drop=True)
    p = pred.reset_index(drop=True)
    peak = t.type_id != 2
    glass = ~peak
    out = {"type": float((t.type_id == p.type_id).mean())}
    for q in ("onset_C", "peak_C"):
        e = (p[q] - t[q])[peak]
        out[q + "_pass"] = float((e.abs() <= 2).mean())
        out[q + "_mae"] = float(e.abs().mean())
    e = (p.tg_C - t.tg_C)[glass]
    out["tg_pass"] = float((e.abs() <= 2).mean())
    out["tg_mae"] = float(e.abs().mean())
    e = (100 * (p.dH - t.dH) / t.dH)[peak]
    out["dH_pass"] = float((e.abs() <= 10).mean())
    out["dH_medape"] = float(e.abs().median())
    out["dH_bias"] = float(e.median())
    return out
