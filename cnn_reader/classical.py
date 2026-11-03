"""Readers without a deep curve model: gradient boosting, fixed seeds.

whole: PCA of the whole downscaled picture -> boosting on the values. It has to read the axes from those components.
trace: the curve digitized from the pixels -> boosting on its position, area and shape; the numbers on the axes
       and in the title still come from a trained StructNet's strip readers, so this one is a hybrid.

Usage: python -X utf8 classical.py whole --n-train 20000
       python -X utf8 classical.py trace --n-train 30000 --cnn-run NAME
Writes runs/classical_<kind>/model.joblib and prints validation metrics.
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from common import ROOT, crops, DATA, load_ink, load_labels, metrics, resize
from models import LOG_AREA_CENTER, decode_struct, to_numpy_readings

N_BINS = 128
TRACE_FIELDS = ("onset_frac", "peak_frac", "tg_frac", "log_area")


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


def trace_of_file(path):
    return trace_features(crops(load_ink(path))[0])


def features(paths, fn, workers=14):
    with Pool(workers) as pool:
        return np.stack(pool.map(fn, paths, chunksize=64))


def reg(seed):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=seed)


def clf(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)


def fit_whole(d, seed):
    x = features([DATA / p for p in d.path], whole_pixels)
    pca = PCA(200, svd_solver="randomized", random_state=seed).fit(x)
    z = pca.transform(x)
    peak = (d.is_step == 0).to_numpy()
    return {"pca": pca, "type": clf(seed).fit(z, d.type_id),
            "onset_C": reg(seed).fit(z[peak], d.onset_C[peak]), "peak_C": reg(seed).fit(z[peak], d.peak_C[peak]),
            "log_dH": reg(seed).fit(z[peak], np.log10(d.dH[peak])), "tg_C": reg(seed).fit(z[~peak], d.tg_C[~peak])}


def predict_whole(models, paths):
    z = models["pca"].transform(features(paths, whole_pixels))
    return pd.DataFrame({"type_id": models["type"].predict(z), "onset_C": models["onset_C"].predict(z),
                         "peak_C": models["peak_C"].predict(z), "tg_C": models["tg_C"].predict(z),
                         "dH": 10.0 ** models["log_dH"].predict(z)})


def fit_trace(d, seed):
    x = features([DATA / p for p in d.path], trace_of_file)
    peak = (d.is_step == 0).to_numpy()
    return {"is_step": clf(seed).fit(x, d.is_step), "visual_up": clf(seed).fit(x, d.visual_up),
            "onset_frac": reg(seed).fit(x[peak], d.onset_frac[peak]), "peak_frac": reg(seed).fit(x[peak], d.peak_frac[peak]),
            "log_area": reg(seed).fit(x[peak], np.log10(d.area_frac[peak])), "tg_frac": reg(seed).fit(x[~peak], d.tg_frac[~peak])}


def strip_readings(cnn_run, paths):
    """All of StructNet's readings for these plots, as numpy arrays."""
    import torch
    from torch.utils.data import DataLoader

    from readers import Images, load_run
    from train import to_device

    device = torch.device("cuda")
    model, kind = load_run(cnn_run, device)
    ds = Images(paths, kind)
    out = []
    with torch.no_grad():
        for inputs, _ in DataLoader(ds, 64, num_workers=8, collate_fn=ds.collate):
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(to_numpy_readings(model(to_device(inputs, device))))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def predict_trace(models, cnn_run, paths):
    x = features(paths, trace_of_file)
    r = strip_readings(cnn_run, paths)
    for k in TRACE_FIELDS:
        r[k] = models[k].predict(x)
    r["log_area"] = r["log_area"] - LOG_AREA_CENTER  # decode_struct adds the center back
    # decode_struct reads these two as logits: positive means yes
    r["is_step"] = models["is_step"].predict(x).astype(float) * 2 - 1
    r["visual_up"] = models["visual_up"].predict(x).astype(float) * 2 - 1
    return decode_struct(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("whole", "trace"))
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--cnn-run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train, val = load_labels("train").iloc[:a.n_train], load_labels("val").iloc[:a.n_val]
    paths = [DATA / p for p in val.path]
    if a.kind == "whole":
        models = fit_whole(train, a.seed)
        pred = predict_whole(models, paths)
    else:
        models = fit_trace(train, a.seed)
        models["cnn_run"] = a.cnn_run
        pred = predict_trace(models, a.cnn_run, paths)
    run = ROOT / "runs" / f"classical_{a.kind}"
    run.mkdir(parents=True, exist_ok=True)
    tmp = run / "model.tmp"
    joblib.dump(models, tmp)
    os.replace(tmp, run / "model.joblib")
    print(a.kind, {k: round(v, 3) for k, v in metrics(val, pred).items()})


if __name__ == "__main__":
    main()
