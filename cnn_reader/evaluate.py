"""Final evaluation of frozen readers. Run once, after all choices were made on the val split.

Usage: python -X utf8 evaluate.py synth RUN [RUN ...]    pass rates on the 10,000 fresh synth plots, overall and per knob level
       python -X utf8 evaluate.py test RUN [RUN ...]     the benchmark's 108 curves, side by side with its saved readers

RUN is a run folder with best.pt, or classical_whole, or classical_trace.
The VLM's readings are taken as known and right (common.add_oracle): these results are an upper bound for a real VLM.
Writes runs/synth_results.csv, or runs/test_table.csv and runs/test_comparison.csv, and each run's raw replies
to runs/<RUN>/test_replies/.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

import benchmark as bm
import classical
import gen_data
from common import DATA, ROOT, add_oracle, geometry_errors, load_labels, metrics
from readers import Images, load_run
from train import predict

sys.path.insert(0, str(bm.REPO))
import render  # noqa: E402
from generator import make_curve  # noqa: E402

KNOBS = ("noise", "baseline", "event", "convention", "units", "style")


def predict_paths(run, paths, oracle):
    """Benchmark values for image files, in order."""
    if run in ("classical_whole", "classical_trace"):
        return classical.predict_paths(joblib.load(ROOT / "runs" / run / "model.joblib"), paths, oracle)
    device = torch.device("cuda")
    model, kind = load_run(run, device)
    ds = Images(paths, kind)
    return predict(model, kind, DataLoader(ds, 64, num_workers=10, collate_fn=ds.collate), device, oracle)


def save_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def rates_with_intervals(truth, pred):
    """metrics() plus Wilson intervals. The number of curves differs by quantity: only the matching events count."""
    m = metrics(truth, pred)
    n_peak, n_glass = int((truth.type_id != 2).sum()), int((truth.type_id == 2).sum())
    for key, n in (("type", len(truth)), ("onset_C_pass", n_peak), ("peak_C_pass", n_peak), ("dH_pass", n_peak),
                   ("tg_pass", n_glass)):
        if n:
            m[key + "_lo"], m[key + "_hi"] = bm.wilson(round(m[key] * n), n)
    return m


def evaluate_synth(runs):
    d = load_labels("synth")
    paths = [DATA / p for p in d.path]
    rows = []
    for run in runs:
        pred = predict_paths(run, paths, d)
        geometry = geometry_errors(d, pred) if "f_a" in pred else {}
        rows.append({"run": run, "knob": "all", "level": "all", "n": len(d), **rates_with_intervals(d, pred), **geometry})
        print(run, {k: round(v, 4) for k, v in rows[-1].items() if isinstance(v, float) and not k.endswith(("_lo", "_hi"))},
              flush=True)
        for knob in KNOBS:
            for level, idx in d.groupby(knob).groups.items():
                rows.append({"run": run, "knob": knob, "level": level, "n": len(idx),
                             **rates_with_intervals(d.loc[idx], pred.loc[idx])})
    save_csv(pd.DataFrame(rows), ROOT / "runs" / "synth_results.csv")


def test_oracle():
    """The VLM's readings of the 108 test plots: each plot is drawn again from its seed to get its axes, and must match
    the committed picture. Only metadata goes in; the right answers are read by the scorer alone."""
    render.plt.close = gen_data._capture_close
    rows, differing = [], []
    for name, png in bm.test_png_paths().items():
        m = json.loads((bm.TEST_DIR / f"{name}.meta.json").read_text(encoding="utf-8"))
        c = make_curve(m["noise"], m["baseline"], m["event"], m["seed"])
        T, y, tl, yl = render.convert(c, m["convention"], m["units"], m["sample_mass_mg"])
        title = f"Sample mass {m['sample_mass_mg']} mg, heating rate {m['heating_rate_K_per_min']:g} K/min"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "x.png"
            render.draw(T, y, tl, yl, m["convention"], m["style"], title, out)
            drawn = np.asarray(Image.open(out).convert("RGB"), dtype=int)
        committed = np.asarray(Image.open(png).convert("RGB"), dtype=int)
        if drawn.shape != committed.shape:
            raise ValueError(f"{name}: a redrawn plot has another size than the committed one")
        differing.append(float((np.abs(drawn - committed).max(axis=2) > 0).mean()))
        c = gen_data._captured
        rows.append(dict(name=name, xlim0=c["xlim"][0], xlim1=c["xlim"][1], ylim0=c["ylim"][0], ylim1=c["ylim"][1],
                         x_step=c["x_step"], y_step=c["y_step"], y_offset_text=c["y_offset_text"], units=m["units"],
                         convention=m["convention"], mass_mg=m["sample_mass_mg"]))
    print(f"redrawn test plots: most differing share of pixels {max(differing):.6f}", flush=True)
    return add_oracle(pd.DataFrame(rows))


def evaluate_test(runs):
    images = bm.test_png_paths()
    oracle = test_oracle()
    if oracle.name.tolist() != list(images):
        raise ValueError("the readings and the images are in different orders")
    saved_curves, saved_errors = bm.saved_readers()
    all_curves, all_errors = [saved_curves], [saved_errors]
    for run in runs:
        pred = predict_paths(run, list(images.values()), oracle)
        replies = {name: bm.reply_text(row) for name, row in zip(images, pred.itertuples())}
        folder = ROOT / "runs" / run / "test_replies"
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in replies.items():
            (folder / f"{name}.txt").write_text(text, encoding="utf-8")
        curves, errors = bm.score_replies(run, replies)
        all_curves.append(curves)
        all_errors.append(errors)
    curves = pd.concat(all_curves, ignore_index=True)
    errors = pd.concat(all_errors, ignore_index=True)
    table = bm.pass_table(curves, errors)
    save_csv(table, ROOT / "runs" / "test_table.csv")
    print(table[["reader", "type_right", "direction_right", "onset_C", "peak_C", "enthalpy_J_per_g", "tg_mid_C",
                 "dH_median_error_pct"]].to_string(index=False))
    vision = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
    comparison = pd.concat([bm.compare(errors, run, vision) for run in runs], ignore_index=True)
    comparison["p_holm"] = bm.holm(comparison.p.tolist())  # over every comparison made in this evaluation
    save_csv(comparison, ROOT / "runs" / "test_comparison.csv")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("synth", "test"))
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.split == "synth":
        evaluate_synth(a.runs)
    else:
        evaluate_test(a.runs)
