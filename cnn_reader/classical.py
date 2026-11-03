"""Readers without a neural network: gradient boosting with fixed seeds. They find the same things as StructNet, and
common.values combines them with the VLM's readings the same way.

whole: PCA of the whole downscaled picture -> everything.
trace: the curve digitized from the pixels -> event position, area, shape, way up; PCA of the axis strips -> ticks.

Usage: python -X utf8 classical.py whole|trace [--n-train 30000]
Writes runs/classical_<kind>/model.joblib and prints validation metrics.
"""
import argparse
import os
from multiprocessing import Pool

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from common import DATA, ORACLE_COLUMNS, ROOT, crops, geometry_errors, load_ink, load_labels, metrics, resize, values

N_BINS = 128
CURVE_TARGETS = ("onset_frac", "peak_frac", "tg_frac", "log_area")
TICK_TARGETS = ("f_a", "f_b", "g_a", "g_b")


def trace_features(curve_view, n_bins=N_BINS):
    """Digitize the curve view: per column the ink-weighted row (0 top .. 1 bottom) and its spread, binned along x.

    Columns without ink take the nearest column's values, so the 5 % margins of the plot are not a jump to zero.
    Faint grid lines are removed first: they are the only ink below half of the darkest ink of the column.
    """
    a = curve_view.copy()
    a[a < 0.5 * a.max(axis=0, keepdims=True)] = 0
    a[a < 0.3] = 0  # a column with only grid or background has no curve in it
    rows = (np.arange(a.shape[0]) + 0.5) / a.shape[0]
    weight = a.sum(axis=0)
    has_ink = weight > 0
    if not has_ink.any():
        raise ValueError("no curve found")
    safe = np.where(has_ink, weight, 1)
    center = (a * rows[:, None]).sum(axis=0) / safe
    spread = np.sqrt(np.maximum((a * rows[:, None] ** 2).sum(axis=0) / safe - center**2, 0))
    cols = np.arange(a.shape[1])
    center = np.interp(cols, cols[has_ink], center[has_ink])
    spread = np.interp(cols, cols[has_ink], spread[has_ink])
    edges = np.linspace(0, a.shape[1], n_bins + 1).astype(int)
    pairs = zip(edges[:-1], edges[1:])
    binned = [(center[i:j].mean(), spread[i:j].mean()) for i, j in pairs]
    return np.asarray(binned, dtype=np.float32).ravel()


def whole_pixels(path):
    return resize(load_ink(path), 100, 160).ravel()


def trace_and_strips(path):
    """Digitized curve, then both axis strips downscaled. All NaN if the axes box or the curve is not found."""
    try:
        curve, xstrip, ystrip = crops(load_ink(path))
        return np.concatenate([trace_features(curve), resize(xstrip, 22, 512).ravel(), resize(ystrip, 256, 40).ravel()])
    except ValueError:
        return np.full(2 * N_BINS + 22 * 512 + 256 * 40, np.nan, dtype=np.float32)


def features(paths, fn, workers=14):
    with Pool(workers) as pool:
        return np.stack(pool.map(fn, paths, chunksize=64))


def reg(seed):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=seed)


def clf(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)


def fit_targets(d):
    peak = (d.is_step == 0).to_numpy()
    return {"onset_frac": (d.onset_frac, peak), "peak_frac": (d.peak_frac, peak), "tg_frac": (d.tg_frac, ~peak),
            "log_area": (np.log10(d.area_frac), peak)}


def fit_on(d, curve_x, tick_x, seed):
    """One boosted model per output. Position and area models only see the events that have them."""
    models = {k: reg(seed).fit(curve_x[m], y[m]) for k, (y, m) in fit_targets(d).items()}
    models["is_step"] = clf(seed).fit(curve_x, d.is_step)
    models["visual_up"] = clf(seed).fit(curve_x[(d.is_step == 0).to_numpy()], d.visual_up[d.is_step == 0])
    for k in TICK_TARGETS:
        models[k] = reg(seed).fit(tick_x, d[k])
    return models


def predict_on(models, curve_x, tick_x, oracle):
    g = {k: models[k].predict(curve_x) for k in ("onset_frac", "peak_frac", "tg_frac")}
    g["area_frac"] = 10.0 ** models["log_area"].predict(curve_x)
    g["is_step"] = models["is_step"].predict(curve_x).astype(bool)
    g["visual_up"] = models["visual_up"].predict(curve_x).astype(bool)
    for k in TICK_TARGETS:
        g[k] = models[k].predict(tick_x)
    g = pd.DataFrame(g)
    return pd.concat([values(g, oracle[ORACLE_COLUMNS]), g], axis=1)


def fit_whole(d, seed):
    pca = PCA(200, svd_solver="randomized", random_state=seed).fit(features([DATA / p for p in d.path], whole_pixels))
    z = pca.transform(features([DATA / p for p in d.path], whole_pixels))
    return {"pca": pca, **fit_on(d, z, z, seed)}


def fit_trace(d, seed):
    x = features([DATA / p for p in d.path], trace_and_strips)
    pca = PCA(64, svd_solver="randomized", random_state=seed).fit(x[:, 2 * N_BINS:])
    return {"strip_pca": pca, **fit_on(d, x[:, :2 * N_BINS], pca.transform(x[:, 2 * N_BINS:]), seed)}


def predict_paths(models, paths, oracle):
    """Benchmark values for image files, in order. A plot whose axes box was not found gets NaN and type_id -1."""
    if "pca" in models:
        z = models["pca"].transform(features(paths, whole_pixels))
        return predict_on(models, z, z, oracle)
    x = features(paths, trace_and_strips)
    readable = np.isfinite(x).all(axis=1)
    strips = models["strip_pca"].transform(np.nan_to_num(x[:, 2 * N_BINS:]))
    out = predict_on(models, x[:, :2 * N_BINS], strips, oracle)
    out.loc[~readable, ["onset_C", "peak_C", "tg_C", "dH"]] = np.nan
    out.loc[~readable, "type_id"] = -1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("whole", "trace"))
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train, val = load_labels("train").iloc[:a.n_train], load_labels("val").iloc[:a.n_val]
    models = (fit_whole if a.kind == "whole" else fit_trace)(train, a.seed)
    run = ROOT / "runs" / f"classical_{a.kind}"
    run.mkdir(parents=True, exist_ok=True)
    tmp = run / "model.tmp"
    joblib.dump(models, tmp)
    os.replace(tmp, run / "model.joblib")
    pred = predict_paths(models, [DATA / p for p in val.path], val)
    print(a.kind, {k: round(v, 3) for k, v in {**metrics(val, pred), **geometry_errors(val, pred)}.items()}, flush=True)


if __name__ == "__main__":
    main()
