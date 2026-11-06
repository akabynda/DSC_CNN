"""Train and evaluate three readers of plots with several events on each curve. Choices use the first rows of events_val only.

flat: 9 slots answer events in any order, and a tag per slot says which curve the event is on.
nested: 3 blocks of 3 slots; a block answers one curve, and its slots the events of that curve.
map: points on a map at 1/4 of the picture's size, with a tag per point; the number of events is not fixed.

Usage: python -X utf8 train_events.py train ARCH --n-train 30000 --epochs 15 --name NAME
       python -X utf8 train_events.py evaluate NAME [--on selection|holdout]
Writes runs/<name>/{config.json, log.csv, best.pt, selection.csv or holdout.csv}.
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
from common import DATA, MAX_EVENTS, ORACLE_COLUMNS, ROOT, load_rgb, metrics
from models import (MAX_ANSWERS, TAG_SIZE, PointNet, SetNet, align_answers, decode_points, decode_set, event_targets,
                    find_points, flat_loss, group_by_tags, nested_loss, point_loss, to_numpy_readings)
from train import save_atomic, to_device
from train_multi import N_SELECT, load_plots

ARCHES = {"flat": (lambda: SetNet(k=MAX_ANSWERS, tag=TAG_SIZE), flat_loss),
          "nested": (lambda: SetNet(k=MAX_ANSWERS), nested_loss),
          "map": (PointNet, point_loss)}
GAP_BINS = [-1, 2, 5, 15, 1000, np.inf]
GAP_NAMES = ["<2 K", "2-5 K", "5-15 K", ">15 K", "none"]


def load_events(split, start=0, stop=None):
    """Labels of plots start..stop-1 of a split, one row per event, with `point_y`: the height of the event's point, as a
    fraction of the whole picture from the bottom."""
    d = load_plots(split, start, stop)
    d["point_y"] = d.ax_bottom + (d.event_y - d.ylim0) / (d.ylim1 - d.ylim0) * d.ax_h
    return d


class EventSets(Dataset):
    def __init__(self, d):
        self.paths = d.groupby("plot_id", sort=False).path.first().tolist()
        self.t = event_targets(d)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return {"image": torch.from_numpy(load_rgb(DATA / self.paths[i], 384, 640))}, {q: v[i] for q, v in self.t.items()}


@torch.no_grad()
def readings(model, arch, loader, device):
    """A reader's raw output over a loader, in plot order: (plots, slots) arrays, or for the map one array per point
    with `plot`, and the ticks per plot."""
    model.eval()
    parts, seen = [], 0
    for inputs, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(to_device(inputs, device))
        if arch == "map":
            o = to_numpy_readings({**find_points(o), "x_ticks": o["x_ticks"], "y_ticks": o["y_ticks"]})
            o["plot"] = o["plot"].astype(np.int64) + seen
            seen += len(o["x_ticks"])
        else:
            o = to_numpy_readings(o)
        parts.append(o)
    return {q: np.concatenate([p[q] for p in parts]) for q in parts[0]}


def best_threshold(plot, score, drawn):
    """The score above which the map's points most often number as many as the events drawn. drawn is per plot."""
    grid = np.arange(0.05, 0.96, 0.05)
    right = [(np.bincount(plot[score >= q], minlength=len(drawn)) == drawn).mean() for q in grid]
    return float(grid[int(np.argmax(right))])


def answers_of(arch, r, d, threshold=None):
    """A reader's answers for the plots of labels d, one row per answer, with values and `group`: which curve the reader
    puts it on. The map's threshold is chosen here if not given. Returns the answers and the threshold."""
    oracle = d.groupby("plot_id", sort=False)[ORACLE_COLUMNS].first().reset_index(drop=True)
    if arch == "map":
        if threshold is None:
            threshold = best_threshold(r["plot"], r["score"], d.groupby("plot_id", sort=False).size().to_numpy())
        pred, keep = decode_points(r, r["x_ticks"], r["y_ticks"], oracle, threshold)
        pred["group"] = group_by_tags(pred.plot_id.to_numpy(), r["tag"][keep], pred.exists.to_numpy())
        return pred, threshold
    pred = decode_set(r, oracle)
    if arch == "flat":
        pred["group"] = group_by_tags(pred.plot_id.to_numpy(), r["tag"].reshape(-1, TAG_SIZE), pred.exists.to_numpy())
    else:
        pred["group"] = np.where(pred.exists, pred.slot // MAX_EVENTS, -1)
    return pred, threshold


def value_checks(t, p):
    """Per event: did each value pass, and does the check apply to it? Frames with the same rows."""
    peak = (t.is_step == 0).to_numpy()
    ok = {"type": (t.type_id == p.type_id).to_numpy(), "onset": ((p.onset_C - t.onset_C).abs() <= 2).to_numpy(),
          "peak": ((p.peak_C - t.peak_C).abs() <= 2).to_numpy(), "tg": ((p.tg_C - t.tg_C).abs() <= 2).to_numpy(),
          "dH": ((100 * (p.dH - t.dH) / t.dH).abs() <= 10).to_numpy()}
    return ok, {"type": np.ones(len(t), dtype=bool), "onset": peak, "peak": peak, "tg": ~peak, "dH": peak}


def plot_results(d, pred, aligned):
    """One row per plot. `pairs` counts the pairs of its true events that both got an answer, and `pairs_right` those the
    reader puts on one curve or on two as drawn. `grouped`: the number of events is right, each has an answer, and every
    pair is right. `all_right`: also every value of every event passes."""
    t = d.reset_index(drop=True)
    plots = t.groupby("plot_id", sort=False)
    n = len(plots)
    on = pred[pred.exists]
    out = pd.DataFrame({"events": plots.size().to_numpy(), "found": np.bincount(on.plot_id, minlength=n),
                        "curves": plots.curve.nunique().to_numpy(),
                        "groups": on.groupby("plot_id").group.nunique().reindex(range(n), fill_value=0).to_numpy()})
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
    return np.mean([m["count"], m["grouped"], m["type"], m["onset_C_pass"], m["peak_C_pass"], m["dH_pass"], m["tg_pass"]])


def train(a):
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {**vars(a), "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}, indent=2))
    build, loss_of = ARCHES[a.arch]
    tr = load_events("events_train", 0, a.n_train)
    val = load_events("events_val", 0, N_SELECT)
    print(f"train {tr.plot_id.max() + 1} plots, {len(tr)} events; val {val.plot_id.max() + 1} plots, {len(val)} events", flush=True)
    kw = dict(num_workers=a.workers, persistent_workers=True, pin_memory=True, prefetch_factor=4)
    train_loader = DataLoader(EventSets(tr), a.batch, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(a.seed), **kw)
    val_loader = DataLoader(EventSets(val), a.batch, **{**kw, "num_workers": 4})

    model = build().to(device)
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
            loss, terms = loss_of(o, targets)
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
        pred, threshold = answers_of(a.arch, readings(model, a.arch, val_loader, device), val)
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
    arch = json.loads((run / "config.json").read_text())["arch"]
    device = torch.device("cuda")
    state = torch.load(run / "best.pt", weights_only=False)
    print("arch", arch, "best epoch", state["epoch"], "threshold", state["threshold"])
    model = ARCHES[arch][0]().to(device)
    model.load_state_dict(state["model"])
    d = load_events("events_val", *((0, N_SELECT) if on == "selection" else (N_SELECT, None)))
    loader = DataLoader(EventSets(d), 64, num_workers=workers, pin_memory=True, prefetch_factor=4)
    pred, _ = answers_of(arch, readings(model, arch, loader, device), d, state["threshold"])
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
    print(t[["group", "level", "plots", "events", "count_%", "curves_%", "pairs_%", "grouped_%", "type_%", "onset_%", "peak_%",
             "tg_%", "dH_%", "all_%"]].to_string(index=False))
    print("all, Wilson 95 % lower bounds:", t.iloc[0][[c for c in t if c.endswith("_low_%")]].to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("arch", choices=ARCHES)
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
