"""Plots with several curves and several events on each curve, from the benchmark's generator.py (imported, unchanged).

Usage: python -X utf8 gen_events.py SPLIT N [--workers 18]
Writes data/<split>/<shard>/<seed>.png and data/<split>/labels.csv with one row per event, the rows of a plot together.
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import gen_multi
from gen_multi import gen_data, generator, render

ROOT = Path(__file__).resolve().parent
FIRST_SEED = {"events_train": 7_000_000, "events_val": 8_000_000}
MAX_EVENTS = 3   # events on one curve
MARGIN_K = 5     # no event reaches closer than this to the edge of the window
REACH = 0.02     # an event ends where it is within this fraction of its height of its level before or after
COLUMNS = ["seed", "path", "curve", "n_curves", "event_number", "n_events", "layout", "colors", "legend", "color", "label",
           "noise", "baseline", "event", "convention", "units", "style", "mass_mg",
           "onset_C", "peak_C", "dH", "tg_C", "event_y", "T_start_C",
           "xlim0", "xlim1", "ylim0", "ylim1", "ax_left", "ax_bottom", "ax_w", "ax_h", "W", "H",
           "y_offset_text", "x_step", "y_step"]


def reach(p):
    """How far an event reaches to the left and to the right of its top or midpoint, in K."""
    x = np.arange(-60, 60, 0.05)
    _, event = generator.baseline_and_event(x, {**p, "event_C": 0.0, "height": 1.0})
    size = np.abs(event)
    moving = (size > REACH) & (size < 1 - REACH) if p["event"] == "glass_transition" else size > REACH
    return float(-x[moving][0]), float(x[moving][-1])


def draw_events(noise, baseline, mid, rng):
    """Settings of the events of one curve, from left to right. The types are independent. The events do not overlap:
    their settings are drawn again until they fit the window side by side, and the room left is split at random."""
    n = int(rng.integers(1, MAX_EVENTS + 1))
    while True:
        params = [generator.draw_params(noise, baseline, str(rng.choice(generator.EVENTS)), rng) for _ in range(n)]
        reaches = [reach(p) for p in params]
        free = generator.WINDOW_K - 2 * MARGIN_K - sum(left + right for left, right in reaches)
        if free >= 0:
            break
    x = mid - generator.WINDOW_K / 2 + MARGIN_K
    for p, (left, right), gap in zip(params, reaches, rng.dirichlet(np.ones(n + 1)) * free):
        p["event_C"] = x + gap + left
        p["window_mid_C"] = mid
        x = p["event_C"] + right
    return params


def lift_low_events(curves):
    """Scale up each event lower than 1/MAX_HEIGHT_RATIO of the highest of the plot to that height, together with its
    baseline and noise settings, which generator.py sets relative to the event. curves is a list of lists of settings."""
    lowest = max(p["height"] for params in curves for p in params) / gen_multi.MAX_HEIGHT_RATIO
    for params in curves:
        for p in params:
            scale = max(1.0, lowest / p["height"])
            for q in gen_multi.SCALED:
                p[q] *= scale


def truth_of(p, fine):
    """The generator's constructions on one event alone, so what the other events of the curve add does not count."""
    _, event = generator.baseline_and_event(fine, p)
    if p["event"] == "glass_transition":
        return {"onset_C": None, "peak_C": None, "dH": None, "tg_C": generator.tg_midpoint(fine, event)}
    t = generator.peak_answers(fine, event)
    return {"onset_C": t["onset_C"], "peak_C": t["peak_C"], "dH": t["enthalpy_J_per_g"], "tg_C": None}


def build_curve(params, rng):
    """One curve: the sum of its events on one baseline. The baseline and the noise are those of its highest event."""
    start = round(params[0]["window_mid_C"] - generator.WINDOW_K / 2, 1)
    T = np.round(np.linspace(start, start + generator.WINDOW_K, 1001), 1)
    fine = np.linspace(start, start + generator.WINDOW_K, 10001)
    highest = max(params, key=lambda p: p["height"])
    clean = generator.baseline_and_event(T, highest)[0] + sum(generator.baseline_and_event(T, p)[1] for p in params)
    return {"T": T, "clean": clean, "noisy": clean + rng.normal(0, highest["noise_sd"], T.size), "params": params,
            "highest": highest, "truth": [truth_of(p, fine) for p in params]}


def make_curves(seed, n):
    """n curves in one temperature window, with noise, baseline and events drawn per curve."""
    mid = np.random.default_rng([seed, 5]).uniform(60, 300)
    settings = []
    for i in range(n):
        rng = np.random.default_rng([seed, 3, i])
        noise, baseline = str(rng.choice(tuple(generator.NOISE_LEVELS))), str(rng.choice(generator.BASELINES))
        settings.append(draw_events(noise, baseline, mid, rng))
    lift_low_events(settings)
    return [build_curve(params, np.random.default_rng([seed, 4, i])) for i, params in enumerate(settings)]


def move_apart(curves, layout, rng):
    """gen_multi.place_vertically, with the same shifts on the curves without noise."""
    before = [c["noisy"][0] for c in curves]
    gen_multi.place_vertically(curves, layout, rng)
    for c, first in zip(curves, before):
        c["clean"] = c["clean"] + c["noisy"][0] - first


def drawn_level(c, temperature, convention, units, mass):
    """The height of a curve without noise at a temperature, in the plot's units and sign."""
    level = np.interp(temperature, c["T"], c["clean"])
    return float(render.convert({"T": c["T"], "noisy": level}, convention, units, mass)[1])


def make_one(job):
    """Draw one plot. Returns one row per event, with `event_y`: the height on the plot of the peak top or the Tg."""
    split, seed = job
    f = gen_multi.plot_factors(seed)
    n = f["n_curves"]
    curves = make_curves(seed, n)
    rng = np.random.default_rng([seed, 6])
    move_apart(curves, f["layout"], rng)
    colors = gen_multi.curve_colors(f["colors"], n, rng)
    labels = gen_multi.curve_labels(n, rng) if f["legend"] else None
    legend_at = str(rng.choice(("upper left", "upper right", "lower left", "lower right")))
    mass = render.sample_mass_mg(seed)
    drawn = [render.convert(c, f["convention"], f["units"], mass) for c in curves]
    T, _, t_label, y_label = drawn[0]
    rel = Path(split) / str(seed // 1000) / f"{seed}.png"
    path = ROOT / "data" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"Sample mass {mass} mg, heating rate {render.HEATING_RATE_K_PER_S * 60:g} K/min"
    gen_multi.draw(T, [d[1] for d in drawn], colors, labels, legend_at, t_label, y_label, f["convention"], f["style"], title,
                   path)
    a = gen_data._captured
    rows = []
    for i, c in enumerate(curves):
        for j, (p, t) in enumerate(zip(c["params"], c["truth"])):
            top = t["peak_C"] if t["tg_C"] is None else t["tg_C"]
            rows.append(dict(seed=seed, path=rel.as_posix(), curve=i, event_number=j, n_events=len(c["params"]), **f,
                             noise=p["noise"], baseline=p["baseline"], event=p["event"], color=colors[i],
                             label=labels[i] if labels else "", mass_mg=mass, **t,
                             event_y=drawn_level(c, top, f["convention"], f["units"], mass), T_start_C=float(c["T"][0]),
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
