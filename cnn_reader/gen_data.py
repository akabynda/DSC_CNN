"""Generate many synthetic DSC plots with the benchmark's own generator.py and render.py (imported, unchanged).

Usage: python -X utf8 gen_data.py SPLIT N [--workers 18]
Splits use seed ranges far from the benchmark's test (1001-1108) and dev (9001-9008) seeds.
Writes data/<split>/<shard>/<seed>.png and data/<split>/labels.csv.
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "dsc-read-bench"))

import render  # noqa: E402
from generator import BASELINES, EVENTS, NOISE_LEVELS, make_curve  # noqa: E402

FIRST_SEED = {"train": 1_000_000, "val": 2_000_000, "synth": 3_000_000}
COLUMNS = ["seed", "path", "noise", "baseline", "event", "convention", "units", "style", "mass_mg",
           "onset_C", "peak_C", "dH", "tg_C", "T_start_C",
           "xlim0", "xlim1", "ylim0", "ylim1", "ax_left", "ax_bottom", "ax_w", "ax_h", "W", "H",
           "y_offset_text", "x_step", "y_step"]

_captured = {}
_orig_close = render.plt.close


def _capture_close(fig):
    """render.draw closes the figure right after saving; read the axes geometry just before that."""
    ax = fig.axes[0]
    x0, y0, w, h = ax.get_position().bounds
    xt, yt = ax.get_xticks(), ax.get_yticks()
    _captured.update(xlim=ax.get_xlim(), ylim=ax.get_ylim(), pos=(x0, y0, w, h),
                     size=(fig.get_size_inches() * 150).round().astype(int).tolist(),
                     y_offset_text=ax.yaxis.get_offset_text().get_text(),
                     x_step=float(xt[1] - xt[0]), y_step=float(yt[1] - yt[0]))
    _orig_close(fig)


def factors(seed):
    """Every knob level drawn at random, on a stream separate from the curve's own."""
    rng = np.random.default_rng([seed, 2])
    return dict(noise=str(rng.choice(tuple(NOISE_LEVELS))), baseline=str(rng.choice(BASELINES)),
                event=str(rng.choice(EVENTS)), convention=str(rng.choice(render.CONVENTIONS)),
                units=str(rng.choice(render.UNITS)), style=str(rng.choice(render.STYLES)))


def make_one(job):
    split, seed = job
    render.plt.close = _capture_close
    f = factors(seed)
    curve = make_curve(f["noise"], f["baseline"], f["event"], seed)
    mass = render.sample_mass_mg(seed)
    T, y, t_label, y_label = render.convert(curve, f["convention"], f["units"], mass)
    rel = Path(split) / str(seed // 1000) / f"{seed}.png"
    path = ROOT / "data" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"Sample mass {mass} mg, heating rate {render.HEATING_RATE_K_PER_S * 60:g} K/min"
    render.draw(T, y, t_label, y_label, f["convention"], f["style"], title, path)
    t, c = curve["truth"], _captured
    return dict(seed=seed, path=rel.as_posix(), **f, mass_mg=mass, onset_C=t["onset_C"], peak_C=t["peak_C"],
                dH=t["enthalpy_J_per_g"], tg_C=t["tg_mid_C"], T_start_C=float(curve["T"][0]),
                xlim0=c["xlim"][0], xlim1=c["xlim"][1], ylim0=c["ylim"][0], ylim1=c["ylim"][1],
                ax_left=c["pos"][0], ax_bottom=c["pos"][1], ax_w=c["pos"][2], ax_h=c["pos"][3],
                W=c["size"][0], H=c["size"][1], y_offset_text=c["y_offset_text"],
                x_step=c["x_step"], y_step=c["y_step"])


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
        for i, row in enumerate(pool.imap(make_one, jobs, chunksize=32), 1):
            w.writerow(row)
            if i % 2000 == 0:
                print(f"{a.split} {i}/{a.n}", flush=True)
    tmp.replace(out)
    print(f"done {a.split} {a.n}", flush=True)
