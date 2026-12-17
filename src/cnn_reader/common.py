"""RGB input, labels, physical values and metrics for DSC event maps."""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TYPES = ("melting", "crystallization", "glass_transition")
RATE = 1 / 6  # K/s, 10 K/min: heating rate of the base protocol
ORACLE_COLUMNS = ["x_a", "x_b", "y_a", "y_b", "M", "K0", "m", "rate", "exo_down"]
MAP_W, MAP_H = 160, 96
BOUNDARY_COLUMNS = ["a_x_frac", "a_y_frac_bottom", "b_x_frac", "b_y_frac_bottom"]


def rgb_pixels(path, h, w, *, sha256=None):
    """Resize the verified generator raster, retaining uint8 samples for caching."""
    source = path
    if sha256 is not None:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError(f"Wrong image digest for {path}")
        source = io.BytesIO(raw)
    with Image.open(source) as image:
        return np.array(image.convert("RGB").resize((w, h), Image.BILINEAR))


def load_rgb(path, h, w, *, sha256=None):
    """Image resized to h x w, as ink per color channel in 0..1 (3 x h x w): white is 0, and a curve keeps its color."""
    img = rgb_pixels(path, h, w, sha256=sha256)
    return 1 - img.astype(np.float32).transpose(2, 0, 1) / 255


def add_oracle(d):
    """Derive axis values and units from the labels. The first and last labeled ticks are a and b,
    counted from the bottom on the y axis."""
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
    for src, dst in (("peak_C", "peak_frac"), ("tg_C", "tg_frac")):
        d[dst] = (d[src] + d.K0 - d.xlim0) / d.xspan
    area_fields = {"area_frac", "area_axes_frac", "area_px2"}
    if area_fields.isdisjoint(d.columns):
        # Older single-scale data has no geometric area in the generator output.
        d["area_frac"] = d.dH * d.rate * d.m / (d.xspan * d.yspan)
    else:
        if not area_fields.issubset(d.columns):
            raise ValueError("Incomplete dscgen peak area columns")
        d["image_area_frac"] = d.area_frac
        d["area_frac"] = d.area_axes_frac
    d["f_a"], d["f_b"] = (d.x_a - d.xlim0) / d.xspan, (d.x_b - d.xlim0) / d.xspan
    d["g_a"], d["g_b"] = (d.y_a - d.ylim0) / d.yspan, (d.y_b - d.ylim0) / d.yspan
    # On the picture: does the event go up? exo_up plots show exo events going up.
    d["visual_up"] = ((d.event == "crystallization") ^ (d.exo_down == 1)).astype(int)
    d["is_step"] = (d.event == "glass_transition").astype(int)
    return d


def in_image(d):
    """Scale ticks and area to the picture and read event geometry on the final raster, y from the bottom."""
    d = d.copy()
    for q in ("f_a", "f_b"):
        d[q] = d.ax_left + d[q] * d.ax_w
    for q in ("g_a", "g_b"):
        d[q] = d.ax_bottom + d[q] * d.ax_h
    if "image_area_frac" in d:
        d["area_frac"] = d.pop("image_area_frac")
        peaks = d.loc[d.is_step == 0, "area_frac"]
        if not (np.isfinite(peaks) & (peaks > 0)).all():
            raise ValueError("Expected positive image areas for all peaks")
    else:
        d["area_frac"] = d.area_frac * d.ax_w * d.ax_h
    fields = ["img_W", "img_H", "peak_x", "peak_y", "tg_x", "tg_y", "start_x", "start_y", "end_x", "end_y"]
    missing = set(fields) - set(d.columns)
    if missing:
        raise ValueError(f"Missing dscgen pixel columns: {sorted(missing)}")
    size = d[["img_W", "img_H"]].to_numpy(dtype=float)
    if not (np.isfinite(size) & (size > 0)).all():
        raise ValueError("Invalid final image size")
    step = d.is_step == 1
    d["peak_frac"] = d.peak_x.where(~step) / d.img_W
    d["tg_frac"] = d.tg_x.where(step) / d.img_W
    d["point_y"] = 1 - d.peak_y.where(~step, d.tg_y) / d.img_H
    for slot, source in (("a", "start"), ("b", "end")):
        d[slot + "_x_frac"] = d[source + "_x"] / d.img_W
        d[slot + "_y_frac_bottom"] = 1 - d[source + "_y"] / d.img_H
    valid = (np.isfinite(d.peak_frac.fillna(d.tg_frac)) & np.isfinite(d.point_y)
             & np.isfinite(boundaries(d)).all(axis=(1, 2)))
    if not valid.all():
        raise ValueError(f"PointNet needs an anchor and two complete boundary points for {d.loc[~valid, 'path'].iloc[0]}")
    return d


def boundaries(d):
    """Two interchangeable (x, y) points for each event."""
    return d[BOUNDARY_COLUMNS].to_numpy(dtype=float).reshape(len(d), 2, 2)


def boundary_error(truth, pred):
    """Smallest worst coordinate error in map cells, pairing whole points one-to-one."""
    def worst(pair):
        return (np.abs(truth - pair) * [MAP_W, MAP_H]).max(axis=(-2, -1))

    return np.minimum(worst(pred), worst(pred[..., ::-1, :]))


def boundary_pass(truth, pred):
    """Both points must be within one cell on each axis. Missing detections fail."""
    # Allow one float32 rounding step in a coordinate normalized to the image.
    limit = 1 + np.finfo(np.float32).eps * max(MAP_W, MAP_H)
    return boundary_error(boundaries(truth), boundaries(pred)) <= limit


def check_plot_scales(d):
    """PointNet decodes all events of a plot with one pair of axes and one conversion to J/g."""
    if (d.panel != 0).any() or (d.axis != "main").any():
        raise ValueError("PointNet requires a single panel with shared main axes")
    if (d.direction != "heating").any() or (d.rate_K_per_min != RATE * 60).any():
        raise ValueError("PointNet assumes heating at 10 K/min")
    mw = (d.units == "C_mW") & (d.x_unit == "°C") & (d.y_unit == "mW")
    wg = (d.units == "K_Wg") & (d.x_unit == "K") & (d.y_unit == "W/g")
    if not (mw | wg).all():
        raise ValueError("PointNet requires the base axis units (°C and mW or K and W/g)")
    if (d.loc[mw].groupby("seed", sort=False).mass_mg.nunique() > 1).any():
        raise ValueError("PointNet requires a shared sample mass for all curves on an mW plot")


def load_labels(split):
    folder = DATA / split
    d = pd.read_csv(folder / "labels.csv")
    check_plot_scales(d)
    # dscgen stores paths relative to its output directory.
    d["path"] = folder.as_posix() + "/" + d.path
    return add_targets(add_oracle(d))


def type_from_logic(is_step, visual_up, exo_down):
    """Event type from what the plot shows. Direction follows from the type. Arrays of 0/1, returns type ids."""
    exo = visual_up ^ exo_down
    return np.where(is_step, 2, np.where(exo, 1, 0))


def values(g, oracle):
    """Convert map geometry (g) and axis metadata (oracle) to physical values, row by row.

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
        "a_C": xlim0 + g.a_x_frac * xspan - o.K0,
        "b_C": xlim0 + g.b_x_frac * xspan - o.K0,
        "peak_C": xlim0 + g.peak_frac * xspan - o.K0,
        "tg_C": xlim0 + g.tg_frac * xspan - o.K0,
        "dH": g.area_frac * xspan * yspan / (o.rate * o.m)})


def metrics(truth, pred):
    """Image-space boundary accuracy and the benchmark checks for type, peak, Tg and enthalpy."""
    t = truth.reset_index(drop=True)
    p = pred.reset_index(drop=True)
    peak = t.type_id != 2
    glass = ~peak
    out = {"type": float((t.type_id == p.type_id).mean()),
           "boundary_pass": float(boundary_pass(t, p).mean())}
    e = (p.peak_C - t.peak_C)[peak]
    out["peak_C_pass"] = float((e.abs() <= 2).mean())
    out["peak_C_mae"] = float(e.abs().mean())
    e = (p.tg_C - t.tg_C)[glass]
    out["tg_pass"] = float((e.abs() <= 2).mean())
    out["tg_mae"] = float(e.abs().mean())
    e = (100 * (p.dH - t.dH) / t.dH)[peak]
    out["dH_pass"] = float((e.abs() <= 10).mean())
    out["dH_medape"] = float(e.abs().median())
    out["dH_bias"] = float(e.median())
    return out
