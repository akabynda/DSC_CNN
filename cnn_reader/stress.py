"""Plots outside the training distribution: the same readers on shifted rendering and shifted curves.

Usage: python -X utf8 stress.py generate [--n 1000]
       python -X utf8 stress.py evaluate RUN [RUN ...]
Seeds start at 4,000,000. Writes data/stress/<scenario>/ and runs/stress_results.csv.
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, REPO, ROOT, add_oracle, add_targets

sys.path.insert(0, str(REPO))
import generator  # noqa: E402
import render  # noqa: E402
import gen_data  # noqa: E402
from gen_data import factors  # noqa: E402

FIRST_SEED = 4_000_000
plt = render.plt


def draw_variant(T, y, t_label, y_label, convention, style, title, path, *, font=None, dpi=150, figsize=None,
                 color=None, lw=None, open_spines=False):
    """render.draw with some of its fixed choices made settable. With no options it gives the same pixels."""
    settings = {"plain": ((7, 4.5), None, 1.2), "printout": ((8, 5), "black", 0.8), "report": ((9, 4), "tab:red", 1.6)}
    size, default_color, default_lw = settings[style]
    context = {"font.family": font} if font else {}
    with plt.rc_context(context):
        fig, ax = plt.subplots(figsize=figsize or size)
        kw = {"lw": lw or default_lw}
        if color or default_color:
            kw["color"] = color or default_color
        ax.plot(T, y, **kw)
        if style == "plain":
            ax.grid(alpha=0.3)
        elif style == "printout":
            ax.minorticks_on()
            ax.tick_params(which="both", direction="in", top=True, right=True)
        else:
            ax.grid(ls="--", alpha=0.5)
            ax.set_facecolor("#f7f7f7")
        if open_spines:
            ax.spines[["top", "right"]].set_visible(False)
        exo = "exo up" if convention == "exo_up" else "exo down"
        ax.set_xlabel(t_label)
        ax.set_ylabel(f"{y_label}, {exo}")
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


def lorentzian(T, center, fwhm, skew):
    """Height 1 at center. skew is ignored. Longer tails than anything in training."""
    return 1 / (1 + ((T - center) / (fwhm / 2)) ** 2)


# name -> options for the plot; "window" and "shape" change the curve; "noise" scales its noise; "jpeg" re-encodes it
SCENARIOS = {
    "control": {},
    "font_serif": {"draw": {"font": "DejaVu Serif"}},
    "font_arial": {"draw": {"font": "Arial"}},
    "dpi_100": {"draw": {"dpi": 100}},
    "dpi_300": {"draw": {"dpi": 300}},
    "figsize_6x4": {"draw": {"figsize": (6, 4)}},
    "figsize_12x4": {"draw": {"figsize": (12, 4)}},
    "green_thick": {"draw": {"color": "tab:green", "lw": 2.5}},
    "jpeg_q40": {"jpeg": 40},
    "open_spines": {"draw": {"open_spines": True}},
    "window_60K": {"window": 60},
    "window_200K": {"window": 200},
    "lorentzian": {"shape": lorentzian},
    "noise_x2": {"noise": 2.0},
}


def make_curve_shifted(f, seed, opts):
    """generator.make_curve under a shifted window, peak shape or noise. The truth is built by the generator's own
    constructions on the shifted noise-free curve, so it stays right for what is drawn."""
    old = generator.WINDOW_K, generator.peak_shape
    generator.WINDOW_K = opts.get("window", generator.WINDOW_K)
    generator.peak_shape = opts.get("shape", generator.peak_shape)
    try:
        c = generator.make_curve(f["noise"], f["baseline"], f["event"], seed)
    finally:
        generator.WINDOW_K, generator.peak_shape = old
    if "noise" in opts:
        extra = np.random.default_rng([seed, 3]).normal(0, c["params"]["noise_sd"], c["T"].size)
        c["noisy"] = c["noisy"] + extra * np.sqrt(opts["noise"] ** 2 - 1)
    return c


def make_one(job):
    name, seed = job
    render.plt.close = gen_data._capture_close  # keeps the axes of the plot that draw_variant closes
    opts = SCENARIOS[name]
    f = factors(seed)
    c = make_curve_shifted(f, seed, opts)
    mass = render.sample_mass_mg(seed)
    T, y, tl, yl = render.convert(c, f["convention"], f["units"], mass)
    rel = Path("stress") / name / f"{seed}.png"
    path = DATA / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    draw_variant(T, y, tl, yl, f["convention"], f["style"],
                 f"Sample mass {mass} mg, heating rate 10 K/min", path, **opts.get("draw", {}))
    if "jpeg" in opts:
        from PIL import Image
        Image.open(path).convert("RGB").save(path.with_suffix(".jpg"), quality=opts["jpeg"])
        path.unlink()
        rel = rel.with_suffix(".jpg")
    t, a = c["truth"], gen_data._captured
    return dict(seed=seed, path=rel.as_posix(), **f, mass_mg=mass, onset_C=t["onset_C"], peak_C=t["peak_C"],
                dH=t["enthalpy_J_per_g"], tg_C=t["tg_mid_C"], xlim0=a["xlim"][0], xlim1=a["xlim"][1],
                ylim0=a["ylim"][0], ylim1=a["ylim"][1], x_step=a["x_step"], y_step=a["y_step"],
                y_offset_text=a["y_offset_text"])


def generate(n, workers):
    for name in SCENARIOS:
        with Pool(workers) as pool:
            rows = pool.map(make_one, [(name, FIRST_SEED + i) for i in range(n)], chunksize=16)
        out = DATA / "stress" / name / "labels.csv"
        tmp = out.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, out)
        print("generated", name, flush=True)


def evaluate(runs):
    from common import geometry_errors
    from evaluate import predict_paths, rates_with_intervals

    rows = []
    for run in runs:
        for name in SCENARIOS:
            d = add_targets(add_oracle(pd.read_csv(DATA / "stress" / name / "labels.csv")))
            pred = predict_paths(run, [DATA / p for p in d.path], d)
            read = pred.onset_C.notna()
            geometry = geometry_errors(d[read], pred[read]) if "f_a" in pred and read.any() else {}
            row = {"run": run, "scenario": name, "n": len(d), "unreadable": int((pred.type_id == -1).sum()),
                   **rates_with_intervals(d, pred), **geometry}
            rows.append(row)
            print(run, name, {k: round(v, 3) for k, v in row.items() if k.endswith("pass") or k == "type"}, flush=True)
    out = ROOT / "runs" / "stress_results.csv"
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("generate", "evaluate"))
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.what == "generate":
        generate(a.n, a.workers)
    else:
        evaluate(a.runs)
