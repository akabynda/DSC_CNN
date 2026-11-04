"""Train and evaluate SetNet on plots with several curves. Choices use the first rows of multi_val only.

Usage: python -X utf8 train_multi.py train --n-train 30000 --epochs 15 --name NAME
       python -X utf8 train_multi.py evaluate NAME
Writes runs/<name>/{config.json, log.csv, best.pt, holdout.csv}.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from benchmark import wilson
from common import DATA, ORACLE_COLUMNS, ROOT, in_image, load_labels, load_rgb, metrics
from models import SetNet, align_answers, decode_set, set_loss, set_targets, to_numpy_readings
from train import save_atomic, to_device

N_SELECT = 2000  # plots of multi_val that pick the epoch; the rest of the split is the holdout


def load_plots(split, start=0, stop=None):
    """Labels of plots start..stop-1 of a split, one row per curve, with fractions of the whole picture and a `plot_id`
    column counting the plots from 0."""
    d = load_labels(split)
    number = d.seed - d.seed.iloc[0]
    d = d[(number >= start) & (number < (stop if stop is not None else np.inf))]
    d = in_image(d).reset_index(drop=True)
    d["plot_id"] = d.seed.ne(d.seed.shift()).cumsum() - 1
    return d


class CurveSets(Dataset):
    def __init__(self, d):
        self.paths = d.path[d.curve == 0].tolist()
        self.t = set_targets(d)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return {"image": torch.from_numpy(load_rgb(DATA / self.paths[i], 384, 640))}, {q: v[i] for q, v in self.t.items()}


@torch.no_grad()
def predict(model, loader, device, d):
    """decode_set's rows for the plots of labels d, which the loader yields in order."""
    model.eval()
    parts = []
    for inputs, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            parts.append(to_numpy_readings(model(to_device(inputs, device))))
    o = {q: np.concatenate([p[q] for p in parts]) for q in parts[0]}
    return decode_set(o, d.loc[d.curve == 0, ORACLE_COLUMNS])


def count_right(d, pred):
    """Per plot: is the number of curves found the number drawn?"""
    return pred.groupby("plot_id").exists.sum().to_numpy() == d.groupby("plot_id", sort=False).size().to_numpy()


def score_of(m):
    """One number to pick the best epoch by: the mean of the count, the type and the pass rates."""
    return np.mean([m["count"], m["type"], m["onset_C_pass"], m["peak_C_pass"], m["dH_pass"], m["tg_pass"]])


def train(a):
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {**vars(a), "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}, indent=2))
    tr = load_plots("multi_train", 0, a.n_train)
    val = load_plots("multi_val", 0, N_SELECT)
    print(f"train {tr.plot_id.max() + 1} plots, {len(tr)} curves; val {val.plot_id.max() + 1} plots, {len(val)} curves", flush=True)
    kw = dict(num_workers=a.workers, persistent_workers=True, pin_memory=True, prefetch_factor=4)
    train_loader = DataLoader(CurveSets(tr), a.batch, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(a.seed), **kw)
    val_loader = DataLoader(CurveSets(val), a.batch, **{**kw, "num_workers": 4})

    model = SetNet().to(device)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")

    best, log = -1.0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        total, terms_sum = 0.0, {}
        for inputs, targets in train_loader:
            inputs, targets = to_device(inputs, device), to_device(targets, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(inputs)
            loss, terms = set_loss(o, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            for k, v in terms.items():
                terms_sum[k] = terms_sum.get(k, 0) + v.item()
        n = len(train_loader)
        pred = predict(model, val_loader, device, val)
        m = {"count": float(count_right(val, pred).mean()), **metrics(val, align_answers(val, pred))}
        s = score_of(m)
        row = {"epoch": epoch, "seconds": round(time.time() - t0), "loss": total / n, "val_score": s, **m,
               **{f"loss_{k}": v / n for k, v in terms_sum.items()}}
        log.append(row)
        tmp = run / "log.csv.tmp"
        pd.DataFrame(log).to_csv(tmp, index=False)
        os.replace(tmp, run / "log.csv")
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if s > best:
            best = s
            save_atomic({"model": model.state_dict(), "epoch": epoch, "val": m}, run / "best.pt")
    print("best val score", best, flush=True)


def group_row(name, level, d, aligned, right):
    """Pass counts of one group of curves, and the Wilson 95 % lower bound of each."""
    t = d.reset_index(drop=True)
    p = aligned.reset_index(drop=True)
    peak = t.is_step == 0
    ok = {"type": t.type_id == p.type_id, "onset": (p.onset_C - t.onset_C).abs() <= 2,
          "peak": (p.peak_C - t.peak_C).abs() <= 2, "tg": (p.tg_C - t.tg_C).abs() <= 2,
          "dH": (100 * (p.dH - t.dH) / t.dH).abs() <= 10}
    masks = {"type": np.ones(len(t), dtype=bool), "onset": peak, "peak": peak, "tg": ~peak, "dH": peak}
    row = {"group": name, "level": level, "plots": t.plot_id.nunique(), "curves": len(t),
           "count_%": round(100 * right[t.plot_id.unique()].mean(), 1)}
    for q, v in ok.items():
        k, n = int(v[masks[q]].sum()), int(masks[q].sum())
        row[q] = f"{k}/{n}"
        row[q + "_%"] = round(100 * k / n, 1) if n else np.nan
        row[q + "_low_%"] = round(100 * wilson(k, n)[0], 1) if n else np.nan
    return row


def evaluate(name, workers):
    device = torch.device("cuda")
    run = ROOT / "runs" / name
    state = torch.load(run / "best.pt", weights_only=False)
    print("best epoch", state["epoch"])
    model = SetNet().to(device)
    model.load_state_dict(state["model"])
    d = load_plots("multi_val", N_SELECT)
    loader = DataLoader(CurveSets(d), 64, num_workers=workers, pin_memory=True, prefetch_factor=4)
    pred = predict(model, loader, device, d)
    aligned = align_answers(d, pred)
    right = count_right(d, pred)

    found = pred.groupby("plot_id").exists.sum().to_numpy()
    drawn = d.groupby("plot_id", sort=False).size().to_numpy()
    print("drawn by found:\n", pd.crosstab(pd.Series(drawn, name="drawn"), pd.Series(found, name="found")).to_string())

    # How close the nearest other event of the plot is. A single curve has none.
    event = d.peak_C.fillna(d.tg_C)
    gaps = [(event[g.index].to_numpy()[:, None] - event[g.index].to_numpy()[None, :]) for _, g in d.groupby("plot_id")]
    near = np.concatenate([np.abs(g + np.diag(np.full(len(g), np.inf))).min(axis=1) for g in gaps])
    d["event_gap"] = pd.cut(near, [-1, 2, 5, 15, 1000, np.inf], labels=["<2 K", "2-5 K", "5-15 K", ">15 K", "alone"])

    rows = [group_row("all", "", d, aligned, right)]
    for knob in ("n_curves", "layout", "colors", "event_gap", "legend", "style", "noise", "event"):
        for level, idx in d.groupby(knob, observed=True).groups.items():
            rows.append(group_row(knob, level, d.loc[idx], aligned.loc[idx], right))
    several = d.n_curves > 1
    for (layout, colors), idx in d[several].groupby(["layout", "colors"]).groups.items():
        rows.append(group_row("several curves", f"{layout}, {colors}", d.loc[idx], aligned.loc[idx], right))
    t = pd.DataFrame(rows)
    tmp = run / "holdout.csv.tmp"
    t.to_csv(tmp, index=False)
    os.replace(tmp, run / "holdout.csv")
    print(t[["group", "level", "plots", "curves", "count_%", "type_%", "onset_%", "peak_%", "tg_%", "dH_%"]].to_string(index=False))
    print("all, Wilson 95 % lower bounds:", t.iloc[0][[c for c in t if c.endswith("_low_%")]].to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--n-train", type=int, default=30_000)
    tr.add_argument("--epochs", type=int, default=15)
    tr.add_argument("--batch", type=int, default=48)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--workers", type=int, default=10)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--name", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("name")
    ev.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.what == "train":
        train(a)
    else:
        evaluate(a.name, a.workers)
