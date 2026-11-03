"""Shared by all image readers: image loading, axes detection, targets and metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPO = ROOT.parent / "dsc-read-bench"
TYPES = ("melting", "crystallization", "glass_transition")
RATE = 1 / 6  # K/s, 10 K/min: read from the plot titles of this benchmark, fixed in all of its curves


def load_ink(path):
    """Image as 'ink' in 0..1: 1 - min(R, G, B). Black, red and blue curves all give high ink on white."""
    img = Image.open(path).convert("RGB")
    return 1 - np.asarray(img, dtype=np.float32).min(axis=2) / 255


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
    """The four views of a plot used by the structured reader."""
    left, right, top, bottom = find_axes(ink)
    curve = resize(ink[top + 2:bottom - 1, left + 2:right - 1], 256, 1024)
    # x strip: same column scale as the curve view; rows keep their pixel size
    xstrip = resize(ink[bottom + 1:, left:right + 1], ink.shape[0] - bottom - 1, 1024)
    xstrip = pad_to(xstrip, 88, 1024)
    # y strip: rows on the same scale as the curve view; columns keep their pixel size
    ystrip = resize(ink[top:bottom + 1, :left], 512, left)
    ystrip = pad_to(ystrip, 512, 160)
    title = pad_to(ink[:top], 56, ink.shape[1])
    title = resize(title, 56, 1024)
    return curve, xstrip, ystrip, title


def load_labels(split):
    d = pd.read_csv(DATA / split / "labels.csv", keep_default_na=True)
    d["type_id"] = d.event.map({t: i for i, t in enumerate(TYPES)})
    d["is_K"] = (d.units == "K_Wg").astype(int)
    d["exo_down"] = (d.convention == "exo_down").astype(int)
    d["yspan"] = d.ylim1 - d.ylim0
    d["xspan"] = d.xlim1 - d.xlim0
    offset = 273.15 * d.is_K
    for src, dst in (("onset_C", "onset_frac"), ("peak_C", "peak_frac"), ("tg_C", "tg_frac")):
        d[dst] = (d[src] + offset - d.xlim0) / d.xspan
    # Area between curve and baseline as a fraction of the axes box. mW = W/g x mg.
    area = d.dH * RATE * np.where(d.is_K == 1, 1.0, d.mass_mg)
    d["area_frac"] = area / (d.xspan * d.yspan)
    # On the picture: does the event go up? exo_up plots show exo events going up.
    goes_up_in_exo_up = d.event == "crystallization"
    d["visual_up"] = (goes_up_in_exo_up ^ (d.exo_down == 1)).astype(int)
    d["is_step"] = (d.event == "glass_transition").astype(int)
    return d


def type_from_logic(is_step, visual_up, exo_down):
    """Event type from what the plot shows. Direction follows from the type. Arrays of 0/1, returns type ids."""
    exo = visual_up ^ exo_down
    return np.where(is_step, 2, np.where(exo, 1, 0))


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
