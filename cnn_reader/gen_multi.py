"""Plots with several curves on one pair of axes, from the benchmark's generator.py (imported, unchanged).

Usage: python -X utf8 gen_multi.py SPLIT N [--workers 18]
Writes data/<split>/<shard>/<seed>.png and data/<split>/labels.csv with one row per curve, the rows of a plot together.
"""
import argparse
import colorsys
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common import MAX_CURVES, REPO

sys.path.insert(0, str(REPO))
import generator  # noqa: E402
import gen_data  # noqa: E402
import render  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parent
plt = render.plt
FIRST_SEED = {"multi_train": 5_000_000, "multi_val": 6_000_000}
LAYOUTS = {"overlaid": 0.0, "shifted": 0.4, "stacked": 1.05}  # steps between curves, in units of the widest curve's range
COLOR_MODES = ("distinct", "close", "same")
PALETTE = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "black")
LOOKS = {"plain": ((7, 4.5), 1.2), "printout": ((8, 5), 0.8), "report": ((9, 4), 1.6)}  # as in render.draw
EVENT_SPREAD_K = 30    # events lie within this of the middle of the shared window
MAX_HEIGHT_RATIO = 5   # no event is scaled lower than this against the highest of its plot, so that it stays visible
SCALED = ("height", "offset", "slope", "bow", "noise_sd")  # all set relative to the event height in generator.py
COLUMNS = ["seed", "path", "curve", "n_curves", "layout", "colors", "legend", "color", "label",
           "noise", "baseline", "event", "convention", "units", "style", "mass_mg",
           "onset_C", "peak_C", "dH", "tg_C", "T_start_C",
           "xlim0", "xlim1", "ylim0", "ylim1", "ax_left", "ax_bottom", "ax_w", "ax_h", "W", "H",
           "y_offset_text", "x_step", "y_step"]


def plot_factors(seed):
    """What the curves of a plot share, on a stream separate from the curves' own."""
    rng = np.random.default_rng([seed, 2])
    return dict(n_curves=int(rng.integers(1, MAX_CURVES + 1)), layout=str(rng.choice(tuple(LAYOUTS))),
                colors=str(rng.choice(COLOR_MODES)), legend=bool(rng.random() < 0.5),
                convention=str(rng.choice(render.CONVENTIONS)), units=str(rng.choice(render.UNITS)),
                style=str(rng.choice(render.STYLES)))


def curve_factors(seed, i):
    rng = np.random.default_rng([seed, 3, i])
    return dict(noise=str(rng.choice(tuple(generator.NOISE_LEVELS))), baseline=str(rng.choice(generator.BASELINES)),
                event=str(rng.choice(generator.EVENTS)))


def make_curve_at(f, seed, event_C, window_mid_C, scale=1.0):
    """generator.make_curve with its event and window given, and scaled in height. The truth is built by the generator's
    own constructions on that curve, so it stays right for what is drawn."""
    orig = generator.draw_params

    def placed(*args):
        p = orig(*args)
        return {**p, "event_C": event_C, "window_mid_C": window_mid_C, **{q: p[q] * scale for q in SCALED}}

    generator.draw_params = placed
    try:
        return generator.make_curve(f["noise"], f["baseline"], f["event"], seed)
    finally:
        generator.draw_params = orig


def make_curves(seed, n):
    """n curves in one temperature window, with events at independent places, and each knob drawn per curve."""
    rng = np.random.default_rng([seed, 5])
    mid = rng.uniform(60, 300)
    kinds = [curve_factors(seed, i) for i in range(n)]
    seeds = [[seed, 4, i] for i in range(n)]
    heights = [generator.draw_params(f["noise"], f["baseline"], f["event"], np.random.default_rng(s))["height"]
               for f, s in zip(kinds, seeds)]
    lowest = max(heights) / MAX_HEIGHT_RATIO
    return kinds, [make_curve_at(f, s, mid + rng.uniform(-EVENT_SPREAD_K, EVENT_SPREAD_K), mid, max(1.0, lowest / h))
                   for f, s, h in zip(kinds, seeds, heights)]


def place_vertically(curves, layout, rng):
    """Move the curves apart as the layout says, in W/g. A constant shift leaves areas and temperatures as they are.
    In the overlaid layout the curves stay where the generator put them, around one level."""
    step = LAYOUTS[layout]
    if step == 0:
        return
    widest = max(np.ptp(c["noisy"]) for c in curves)
    for c, level in zip(curves, rng.permutation(len(curves))):
        c["noisy"] = c["noisy"] - (c["noisy"].max() + c["noisy"].min()) / 2 + level * step * widest


def curve_colors(mode, n, rng):
    """Hex colors of n curves: all different, shades that differ slightly around one color, or a single color."""
    if mode == "distinct":
        return [to_hex(c) for c in rng.choice(PALETTE, n, replace=False)]
    base = to_rgb(str(rng.choice(PALETTE)))
    if mode == "same":
        return [to_hex(base)] * n
    h, s, v = colorsys.rgb_to_hsv(*base)
    return [to_hex(colorsys.hsv_to_rgb((h + rng.uniform(-0.02, 0.02)) % 1, np.clip(s + rng.uniform(-0.12, 0.12), 0, 1),
                                       np.clip(v + rng.uniform(-0.12, 0.12), 0, 1))) for _ in range(n)]


def curve_labels(n, rng):
    names = ("Curve {}", "Sample {}", "{}")[rng.integers(3)]
    return [names.format("ABC"[i] if names.startswith("Sample") else i + 1) for i in range(n)]


def draw(T, ys, colors, labels, legend_at, t_label, y_label, convention, style, title, path):
    """Save one plot, in the look of render.draw for the style, with the given colors, and a legend if labels are given."""
    size, lw = LOOKS[style]
    fig, ax = plt.subplots(figsize=size)
    for y, color, label in zip(ys, colors, labels or [None] * len(ys)):
        ax.plot(T, y, color=color, lw=lw, label=label)
    if style == "plain":
        ax.grid(alpha=0.3)
    elif style == "printout":
        ax.minorticks_on()
        ax.tick_params(which="both", direction="in", top=True, right=True)
    else:
        ax.grid(ls="--", alpha=0.5)
        ax.set_facecolor("#f7f7f7")
    if labels:
        ax.legend(loc=legend_at, fontsize=8)
    exo = "exo up" if convention == "exo_up" else "exo down"
    ax.set_xlabel(t_label)
    ax.set_ylabel(f"{y_label}, {exo}")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    gen_data._capture_close(fig)  # reads the axes geometry, then closes


def make_one(job):
    """Draw one plot. Returns one row per curve."""
    split, seed = job
    f = plot_factors(seed)
    n = f["n_curves"]
    kinds, curves = make_curves(seed, n)
    rng = np.random.default_rng([seed, 6])
    place_vertically(curves, f["layout"], rng)
    colors = curve_colors(f["colors"], n, rng)
    labels = curve_labels(n, rng) if f["legend"] else None
    legend_at = str(rng.choice(("upper left", "upper right", "lower left", "lower right")))
    mass = render.sample_mass_mg(seed)
    drawn = [render.convert(c, f["convention"], f["units"], mass) for c in curves]
    T, _, t_label, y_label = drawn[0]
    rel = Path(split) / str(seed // 1000) / f"{seed}.png"
    path = ROOT / "data" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"Sample mass {mass} mg, heating rate {render.HEATING_RATE_K_PER_S * 60:g} K/min"
    draw(T, [d[1] for d in drawn], colors, labels, legend_at, t_label, y_label, f["convention"], f["style"], title, path)
    a = gen_data._captured
    rows = []
    for i, (kind, c) in enumerate(zip(kinds, curves)):
        t = c["truth"]
        rows.append(dict(seed=seed, path=rel.as_posix(), curve=i, **f, **kind, color=colors[i],
                         label=labels[i] if labels else "", mass_mg=mass, onset_C=t["onset_C"], peak_C=t["peak_C"],
                         dH=t["enthalpy_J_per_g"], tg_C=t["tg_mid_C"], T_start_C=float(c["T"][0]),
                         xlim0=a["xlim"][0], xlim1=a["xlim"][1], ylim0=a["ylim"][0], ylim1=a["ylim"][1],
                         ax_left=a["pos"][0], ax_bottom=a["pos"][1], ax_w=a["pos"][2], ax_h=a["pos"][3],
                         W=a["size"][0], H=a["size"][1], y_offset_text=a["y_offset_text"],
                         x_step=a["x_step"], y_step=a["y_step"]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=FIRST_SEED)
    ap.add_argument("n", type=int)
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    first = FIRST_SEED[a.split]
    jobs = [(a.split, s) for s in range(first, first + a.n)]
    out = ROOT / "data" / a.split / "labels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")  # labels.csv only appears once the whole split is done
    with Pool(a.workers) as pool, open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for i, rows in enumerate(pool.imap(make_one, jobs, chunksize=32), 1):
            w.writerows(rows)
            if i % 2000 == 0:
                print(f"{a.split} {i}/{a.n}", flush=True)
    tmp.replace(out)
    print(f"done {a.split} {a.n}", flush=True)
