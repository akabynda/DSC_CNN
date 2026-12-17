"""Train and evaluate PointNet on DSC event maps.

Usage: python -X utf8 -m cnn_reader.train_events train map --name NAME [--n-train N]
       python -X utf8 -m cnn_reader.train_events evaluate NAME [--on selection|holdout]
Writes runs/<name>/{config.json, log.csv, best.pt, selection.csv or holdout.csv}.
"""
import argparse
import json
import math
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .common import MAP_H, MAP_W, ORACLE_COLUMNS, ROOT, boundary_pass, in_image, load_labels, load_rgb, metrics
from .models import (PointNet, align_answers, decode_points, event_targets, find_points, group_by_tags,
                    point_loss, to_numpy_readings)

N_SELECT = 2000  # first plots of events_val for epoch and threshold selection
GAP_BINS = [-1, 2, 5, 15, 1000, np.inf]
GAP_NAMES = ["<2 K", "2-5 K", "5-15 K", ">15 K", "none"]


def to_device(tree, device):
    return {k: v.to(device, non_blocking=True, dtype=torch.float32 if v.is_floating_point() else None)
            for k, v in tree.items()}


def save_atomic(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_events(split, start=0, stop=None):
    """Labels of plots start..stop-1 of a split, one row per event, with `point_y`: the height of the event's point, as a
    fraction of the whole picture from the bottom."""
    d = load_labels(split)
    # Failed seeds leave gaps. Count plots with labels in file order.
    plot = d.seed.ne(d.seed.shift()).cumsum() - 1
    selected = (plot >= start) & (plot < (stop if stop is not None else np.inf))
    d = in_image(d.loc[selected]).reset_index(drop=True)
    d["plot_id"] = plot[selected].to_numpy() - start
    return d


class EventSets(Dataset):
    def __init__(self, d):
        self.paths = d.groupby("plot_id", sort=False).path.first().tolist()
        self.t = event_targets(d)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = torch.from_numpy(load_rgb(self.paths[i], MAP_H * 4, MAP_W * 4))
        return {"image": image}, {q: v[i] for q, v in self.t.items()}


@torch.no_grad()
def readings(model, loader, device):
    """Point detections with their plot indices, plus the ticks of each plot in loader order."""
    model.eval()
    parts, seen = [], 0
    for inputs, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(to_device(inputs, device))
        o = to_numpy_readings({**find_points(o), "x_ticks": o["x_ticks"], "y_ticks": o["y_ticks"]})
        o["plot"] = o["plot"].astype(np.int64) + seen
        seen += len(o["x_ticks"])
        parts.append(o)
    return {q: np.concatenate([p[q] for p in parts]) for q in parts[0]}


def best_threshold(plot, score, drawn):
    """The score above which the map's points most often number as many as the events drawn. drawn is per plot."""
    grid = np.arange(0.05, 0.96, 0.05)
    right = [(np.bincount(plot[score >= q], minlength=len(drawn)) == drawn).mean() for q in grid]
    return float(grid[int(np.argmax(right))])


def answers_of(r, d, threshold=None):
    """A reader's answers for the plots of labels d, one row per answer, with values and `group`: which curve the reader
    puts it on. The map's threshold is chosen here if not given. Returns the answers and the threshold."""
    oracle = d.groupby("plot_id", sort=False)[ORACLE_COLUMNS].first().reset_index(drop=True)
    if threshold is None:
        threshold = best_threshold(r["plot"], r["score"], d.groupby("plot_id", sort=False).size().to_numpy())
    pred, keep = decode_points(r, r["x_ticks"], r["y_ticks"], oracle, threshold)
    pred["group"] = group_by_tags(pred.plot_id.to_numpy(), r["tag"][keep])
    return pred, threshold


def value_checks(t, p):
    """Per event: did each value pass, and does the check apply to it? Frames with the same rows."""
    peak = (t.is_step == 0).to_numpy()
    ok = {"type": (t.type_id == p.type_id).to_numpy(), "boundary": boundary_pass(t, p),
          "peak": ((p.peak_C - t.peak_C).abs() <= 2).to_numpy(), "tg": ((p.tg_C - t.tg_C).abs() <= 2).to_numpy(),
          "dH": ((100 * (p.dH - t.dH) / t.dH).abs() <= 10).to_numpy()}
    every = np.ones(len(t), dtype=bool)
    return ok, {"type": every, "boundary": every, "peak": peak, "tg": ~peak, "dH": peak}


def plot_results(d, pred, aligned):
    """One row per plot. `pairs` counts the pairs of its true events that both got an answer, and `pairs_right` those the
    reader puts on one curve or on two as drawn. `grouped`: the number of events is right, each has an answer, and every
    pair is right. `all_right`: also every value of every event passes."""
    t = d.reset_index(drop=True)
    plots = t.groupby("plot_id", sort=False)
    n = len(plots)
    out = pd.DataFrame({"events": plots.size().to_numpy(), "found": np.bincount(pred.plot_id, minlength=n),
                        "curves": plots.curve.nunique().to_numpy(),
                        "groups": pred.groupby("plot_id").group.nunique().reindex(range(n), fill_value=0).to_numpy()})
    group, curve = aligned.group.to_numpy(dtype=float), t.curve.to_numpy()
    pairs, right, answered = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
    for b, idx in plots.indices.items():
        g, c = group[idx], curve[idx]
        have = ~np.isnan(g)
        upper = np.triu(np.ones((len(idx), len(idx)), dtype=bool), 1) & have[:, None] & have[None, :]
        agree = (g[:, None] == g[None, :]) == (c[:, None] == c[None, :])
        pairs[b], right[b], answered[b] = upper.sum(), (upper & agree).sum(), have.all()
    ok, used = value_checks(t, aligned)
    miss = {q: np.bincount(t.plot_id, used[q] & ~ok[q], n) > 0 for q in ok}
    out["pairs"], out["pairs_right"] = pairs, right
    out["count_right"] = out.events == out.found
    out["curves_right"] = out.curves == out.groups
    out["grouped"] = out.count_right & answered & (pairs == right)
    out["values_right"] = ~np.logical_or.reduce(list(miss.values()))
    out["values_but_dH_right"] = ~np.logical_or.reduce([v for q, v in miss.items() if q != "dH"])
    out["all_right"] = out.count_right & out.grouped & out.values_right
    return out


def scores(d, pred):
    """All pass rates of a reader on labels d, as one dict."""
    aligned = align_answers(d, pred)
    p = plot_results(d, pred, aligned)
    return {"count": float(p.count_right.mean()), "curves": float(p.curves_right.mean()),
            "pairs": float(p.pairs_right.sum() / max(p.pairs.sum(), 1)), "grouped": float(p.grouped.mean()),
            "all_right": float(p.all_right.mean()), **metrics(d, aligned)}


def score_of(m):
    """One number to pick the best epoch by: the mean of the count, the grouping, the type and the pass rates."""
    return np.mean([m["count"], m["grouped"], m["type"], m["boundary_pass"], m["peak_C_pass"], m["dH_pass"], m["tg_pass"]])


def check_selection(d):
    """Both denominators of the physical pass rates must be nonzero for epoch selection."""
    if not (d.is_step.eq(0).any() and d.is_step.eq(1).any()):
        raise ValueError("Epoch selection requires both peaks and glass transitions in events_val")


def train(a):
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    val = load_events("events_val", 0, N_SELECT)
    check_selection(val)
    tr = load_events("events_train", 0, a.n_train)
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {**vars(a), "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}, indent=2))
    print(f"train {tr.plot_id.max() + 1} plots, {len(tr)} events; val {val.plot_id.max() + 1} plots, {len(val)} events", flush=True)
    kw = dict(num_workers=a.workers, persistent_workers=True, pin_memory=True, prefetch_factor=4)
    train_loader = DataLoader(EventSets(tr), a.batch, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(a.seed), **kw)
    val_loader = DataLoader(EventSets(val), a.batch, **{**kw, "num_workers": 4})

    model = PointNet().to(device)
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
            loss, terms = point_loss(o, targets)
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
        pred, threshold = answers_of(readings(model, val_loader, device), val)
        m = scores(val, pred)
        s = score_of(m)
        row = {"epoch": epoch, "seconds": round(time.time() - t0), "loss": total / n, "val_score": s, **m,
               "threshold": threshold or 0.0, **{f"loss_{k}": v / n for k, v in terms_sum.items()}}
        log.append(row)
        tmp = run / "log.csv.tmp"
        pd.DataFrame(log).to_csv(tmp, index=False)
        os.replace(tmp, run / "log.csv")
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if s > best:
            best = s
            save_atomic({"model": model.state_dict(), "epoch": epoch, "val": m, "threshold": threshold}, run / "best.pt")
    print("best val score", best, flush=True)


def gaps(d, same_curve):
    """How far each event is from the nearest other event, in K, on its own curve or on other curves. inf if there is none."""
    event, curve = d.peak_C.fillna(d.tg_C).to_numpy(), d.curve.to_numpy()
    out = np.full(len(d), np.inf)
    for idx in d.groupby("plot_id", sort=False).indices.values():
        e, c = event[idx], curve[idx]
        gap = np.abs(e[:, None] - e[None, :])
        keep = (c[:, None] == c[None, :]) if same_curve else (c[:, None] != c[None, :])
        gap[~keep | np.eye(len(idx), dtype=bool)] = np.inf
        out[idx] = gap.min(axis=1)
    return out


def wilson(k, n, z=1.959964):
    """Wilson score interval for k successes in n trials, as fractions."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def group_row(name, level, d, aligned, plots):
    """Pass rates of one group of events and of the plots they are on, with Wilson 95 % lower bounds for the values."""
    t, p = d.reset_index(drop=True), aligned.reset_index(drop=True)
    s = plots.loc[t.plot_id.unique()]
    row = {"group": name, "level": level, "plots": len(s), "events": len(t)}
    for q, v in (("count", s.count_right), ("curves", s.curves_right), ("grouped", s.grouped),
                 ("values", s.values_right), ("but_dH", s.values_but_dH_right), ("all", s.all_right)):
        row[q + "_%"] = round(100 * v.mean(), 1)
    row["pairs_%"] = round(100 * s.pairs_right.sum() / s.pairs.sum(), 1) if s.pairs.sum() else np.nan
    ok, used = value_checks(t, p)
    for q in ok:
        k, n = int((ok[q] & used[q]).sum()), int(used[q].sum())
        row[q] = f"{k}/{n}"
        row[q + "_%"] = round(100 * k / n, 1) if n else np.nan
        row[q + "_low_%"] = round(100 * wilson(k, n)[0], 1) if n else np.nan
    return row


def evaluate(name, on, workers):
    run = ROOT / "runs" / name
    device = torch.device("cuda")
    state = torch.load(run / "best.pt", weights_only=False)
    print("best epoch", state["epoch"], "threshold", state["threshold"])
    model = PointNet().to(device)
    model.load_state_dict(state["model"])
    d = load_events("events_val", *((0, N_SELECT) if on == "selection" else (N_SELECT, None)))
    loader = DataLoader(EventSets(d), 64, num_workers=workers, pin_memory=True, prefetch_factor=4)
    pred, _ = answers_of(readings(model, loader, device), d, state["threshold"])
    aligned = align_answers(d, pred)
    plots = plot_results(d, pred, aligned)
    print("events drawn by found:\n", pd.crosstab(plots.events.rename("drawn"), plots.found).to_string())

    d["events_on_plot"] = plots.events.to_numpy()[d.plot_id]
    d["gap_same_curve"] = pd.cut(gaps(d, True), [-1, 15, 30, 1000, np.inf], labels=["<15 K", "15-30 K", ">30 K", "none"])
    d["gap_other_curve"] = pd.cut(gaps(d, False), GAP_BINS, labels=GAP_NAMES)
    rows = [group_row("all", "", d, aligned, plots)]
    several = d.n_curves > 1
    rows.append(group_row("several curves", "all", d[several], aligned[several], plots))
    for knob in ("n_curves", "n_events", "events_on_plot", "layout", "colors", "legend", "style", "noise", "event",
                 "gap_same_curve", "gap_other_curve"):
        for level, idx in d.groupby(knob, observed=True).groups.items():
            rows.append(group_row(knob, level, d.loc[idx], aligned.loc[idx], plots))
    for (layout, colors), idx in d[several].groupby(["layout", "colors"]).groups.items():
        rows.append(group_row("several curves", f"{layout}, {colors}", d.loc[idx], aligned.loc[idx], plots))
    t = pd.DataFrame(rows)
    tmp = run / f"{on}.csv.tmp"
    t.to_csv(tmp, index=False)
    os.replace(tmp, run / f"{on}.csv")
    print(t[["group", "level", "plots", "events", "count_%", "curves_%", "pairs_%", "grouped_%", "type_%", "boundary_%", "peak_%",
             "tg_%", "dH_%", "all_%"]].to_string(index=False))
    print("all, Wilson 95 % lower bounds:", t.iloc[0][[c for c in t if c.endswith("_low_%")]].to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("arch", choices=("map",))
    tr.add_argument("--n-train", type=int, default=30_000)
    tr.add_argument("--epochs", type=int, default=15)
    tr.add_argument("--batch", type=int, default=48)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--workers", type=int, default=10)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--name", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("name")
    ev.add_argument("--on", choices=("selection", "holdout"), default="holdout")
    ev.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.what == "train":
        train(a)
    else:
        evaluate(a.name, a.on, a.workers)
