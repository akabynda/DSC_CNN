"""Train a CNN reader on generated plots. Tuning uses the val split only, never the benchmark's test set.

Usage: python -X utf8 train.py e2e|struct|direct --train-split train --n-train 100000 --epochs 15 --name NAME
Writes runs/<name>/{config.json, log.csv, best.pt}.
"""
import argparse
import json
import os
import platform
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from common import DATA, ORACLE_COLUMNS, ROOT, crops, geometry_errors, in_image, load_ink, load_labels, metrics, resize
from models import MODELS, to_numpy_readings


def model_input(kind, ink):
    """Network input from a plot's ink array."""
    if kind == "e2e":
        return {"image": torch.from_numpy(resize(ink, 400, 640))[None]}
    if kind == "direct":
        return {"image": torch.from_numpy(resize(ink, 384, 640))[None]}
    curve, xstrip, ystrip = crops(ink)
    return {"curve": torch.from_numpy(curve)[None], "xstrip": torch.from_numpy(xstrip)[None],
            "ystrip": torch.from_numpy(ystrip)[None]}


class Plots(Dataset):
    def __init__(self, frame, kind):
        self.rows = [SimpleNamespace(**r) for r in frame.to_dict("records")]  # picklable for loader workers
        self.kind = kind
        self.make_targets = MODELS[kind][3]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return model_input(self.kind, load_ink(DATA / r.path)), self.make_targets(r)


def to_device(tree, device):
    return {k: v.to(device, non_blocking=True, dtype=torch.float32 if v.is_floating_point() else None)
            for k, v in tree.items()}


@torch.no_grad()
def predict(model, kind, loader, device, oracle):
    """Benchmark values for every plot in the loader, in order. oracle holds the VLM's readings of the same plots, in
    the same order. The loader yields (inputs, targets) or (inputs, readable flags); a plot flagged unreadable gets
    type_id -1 and NaN values, which count as misses."""
    model.eval()
    decode = MODELS[kind][2]
    oracle = oracle[ORACLE_COLUMNS]  # nothing else may reach the decoder
    frames, done = [], 0
    for inputs, second in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(to_device(inputs, device))
        readings = to_numpy_readings(o)
        n = len(next(iter(readings.values())))
        frame = decode(readings, oracle.iloc[done:done + n])
        done += n
        if isinstance(second, torch.Tensor):
            unreadable = ~second.numpy()
            frame.loc[unreadable, ["onset_C", "peak_C", "tg_C", "dH"]] = np.nan
            frame.loc[unreadable, "type_id"] = -1
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def score_of(m):
    """One number to pick the best epoch by: the mean of the benchmark's pass rates and the type accuracy."""
    return np.mean([m["type"], m["onset_C_pass"], m["peak_C_pass"], m["dH_pass"], m["tg_pass"]])


def save_atomic(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=MODELS)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--train-skip", type=int, default=0, help="leave out the first rows of the train split")
    ap.add_argument("--n-train", type=int, default=100_000)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(
        {**vars(a), "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}, indent=2))

    make_model, loss_fn, _, _ = MODELS[a.kind]
    train = load_labels(a.train_split).iloc[a.train_skip:a.train_skip + a.n_train]
    val = load_labels("val").iloc[:a.n_val]
    if a.kind == "direct":
        train, val = in_image(train), in_image(val)
    print(f"train {len(train)} val {len(val)}", flush=True)
    kw = dict(num_workers=a.workers, persistent_workers=True, pin_memory=True, prefetch_factor=4)
    train_loader = DataLoader(Plots(train, a.kind), a.batch, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(a.seed), **kw)
    val_loader = DataLoader(Plots(val, a.kind), a.batch * 2, **{**kw, "num_workers": 4})

    model = make_model().to(device)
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
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(inputs)
                loss, terms = loss_fn(o, targets)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            for k, v in terms.items():
                terms_sum[k] = terms_sum.get(k, 0) + v.item()
        n = len(train_loader)
        pred = predict(model, a.kind, val_loader, device, val)
        m = metrics(val, pred)
        s = score_of(m)
        if a.kind != "e2e":
            m |= geometry_errors(val, pred)
        row = {"epoch": epoch, "seconds": round(time.time() - t0), "loss": total / n, "val_score": s, **m,
               **{f"loss_{k}": v / n for k, v in terms_sum.items()}}
        log.append(row)
        tmp = run / "log.csv.tmp"
        pd.DataFrame(log).to_csv(tmp, index=False)
        os.replace(tmp, run / "log.csv")
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in list(row.items())[:15]),
              flush=True)
        if s > best:
            best = s
            save_atomic({"model": model.state_dict(), "kind": a.kind, "epoch": epoch, "val": m}, run / "best.pt")
    print("best val score", best, flush=True)


if __name__ == "__main__":
    main()
