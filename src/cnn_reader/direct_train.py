"""Fit the image-only PointNet on disjoint train, selection and test images in seed order."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict

import numpy as np
import torch

from .common import DATA, MAP_H, MAP_W, ROOT
from .direct import (HEAT, KIND, SCORE, DirectNet, Scale, direct_loss, median_prediction, metrics, pixels, predict,
                    read_plots, reading, targets)
from .train_events import save_atomic


def split_plots(plots, train, val, test):
    if min(train, val, test) < 1 or len(plots) != train + val + test:
        raise ValueError(f"Expected {train}+{val}+{test} images, found {len(plots)}")
    return plots[:train], plots[train:train + val], plots[train + val:]


def paired_split(groups, extra):
    """Split first, then attach alternate images by seed. An absent alternate never removes an original."""
    split = {p.seed: i for i, g in enumerate(groups) for p in g}
    events = {p.seed: p.events[:, KIND:HEAT] for g in groups for p in g}
    fingerprints = {p.digest for g in groups for p in g}
    merged = [list(g) for g in groups]
    for p in extra:
        if p.seed not in split or p.digest in fingerprints:
            raise ValueError(f"Unknown seed or repeated paired image for {p.seed}")
        if np.isfinite(p.events[:, HEAT]).any():
            raise ValueError(f"Expected hidden y-axis numbers at {p.path}")
        if not np.array_equal(p.events[:, KIND:HEAT], events[p.seed]):
            raise ValueError(f"Different physical events for paired seed {p.seed}")
        fingerprints.add(p.digest)
        merged[split[p.seed]].append(p)
    return merged


def cache(plots):
    """Keep resized uint8 RGB inputs in CPU memory for a small trial."""
    data = torch.empty((len(plots), 4 * MAP_H, 4 * MAP_W, 3), dtype=torch.uint8)
    for i, plot in enumerate(plots):
        data[i].copy_(torch.from_numpy(pixels(plot)))
    return data


def run_epoch(net, scale, rgb, events, batch, training=None):
    """Return mean batch loss terms and, during evaluation, detections at each image's local maxima."""
    net.train(training is not None)
    predictions, sums = [], {}
    order = torch.randperm(len(rgb)) if training else torch.arange(len(rgb))
    for indices in order.split(batch):
        image = 1 - rgb[indices].to("cuda").permute(0, 3, 1, 2).float() / 255
        y = targets([events[i] for i in indices.tolist()], scale)
        y = {k: v.to("cuda") for k, v in y.items()}
        with torch.set_grad_enabled(training is not None):
            with torch.autocast("cuda", dtype=torch.float16):
                out = net(image)
            loss, terms = direct_loss(out, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite direct loss")
        for label, value in {"loss": loss, **terms}.items():
            sums[label] = sums.get(label, 0) + value.detach() * len(indices)
        if training:
            opt, scheduler, scaler = training
            opt.zero_grad(set_to_none=True)
            initial_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 20.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= initial_scale:
                scheduler.step()
        else:
            predictions.extend(predict(out, scale))
    return {k: v.item() / len(rgb) for k, v in sums.items()}, predictions


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("The direct trial requires CUDA")
    if not args.name.startswith("direct_") or not args.name.replace("_", "").isalnum():
        raise ValueError("Use direct_ followed by a run name with letters, digits and underscores")
    if args.batch < 1 or args.epochs < 1:
        raise ValueError("Batch and epoch count must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    folder = DATA / args.data
    run = ROOT / "runs" / args.name
    groups = split_plots(read_plots(folder), args.train, args.val, args.test)
    folders = [folder, DATA / args.paired]
    train, val, test = paired_split(groups, read_plots(folders[1], require_hidden=True))
    train_y, val_y = [[p.events for p in group] for group in (train, val)]
    scale = Scale.fit(train_y)
    baseline = median_prediction(train_y)
    run.mkdir(parents=True, exist_ok=False)
    hashes = {f"{base.name}/{k}": hashlib.sha256((base / k).read_bytes()).hexdigest()
              for base in folders for k in ("labels.csv", "plots.jsonl")}
    write_json(run / "config.json", {**vars(args), "python": platform.python_version(), "torch": str(torch.__version__),
                                    "numpy": np.__version__, "gpu": torch.cuda.get_device_name(), "sha256": hashes,
                                    "scale": asdict(scale), "median_values": baseline.tolist(),
                                    "splits": {k: [p.seed for p in g] for k, g in zip(("train", "val", "test"), (train, val, test))}})
    print(f"Loading {len(train)} train and {len(val)} selection plots on {torch.cuda.get_device_name()}", flush=True)
    train_x, val_x = cache(train), cache(val)
    net = DirectNet().to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(train) / args.batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    best_loss, log = np.inf, []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        tr, _ = run_epoch(net, scale, train_x, train_y, args.batch, (opt, scheduler, scaler))
        validation, answers = run_epoch(net, scale, val_x, val_y, args.batch)
        candidates = [(q / 100, metrics(val_y, answers, q / 100)) for q in range(5, 96, 5)]
        threshold, scores = max(candidates, key=lambda pair: pair[1]["f1"])
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            save_atomic({"model": net.state_dict(), "scale": asdict(scale), "threshold": threshold, "epoch": epoch},
                        run / "best.pt")
        row = dict(epoch=epoch, seconds=round(time.monotonic() - start, 2), threshold=threshold,
                   peak_vram_mib=torch.cuda.max_memory_reserved() // 2**20, **tr,
                   **{"val_" + k: v for k, v in validation.items()}, **scores)
        log.append(row)
        tmp = run / "log.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            writer.writeheader()
            writer.writerows(log)
        os.replace(tmp, run / "log.csv")
        print(json.dumps(row, allow_nan=False), flush=True)

    del train_x, val_x
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state["model"])
    test_y = [p.events for p in test]
    _, answers = run_epoch(net, scale, cache(test), test_y, args.batch)
    report = dict(epoch=state["epoch"], threshold=state["threshold"],
                  direct=metrics(test_y, answers, state["threshold"]),
                  medians=metrics(test_y, answers, state["threshold"], baseline),
                  original=metrics(test_y[:args.test], answers[:args.test], state["threshold"]))
    if len(test) > args.test:
        report["no_y"] = metrics(test_y[args.test:], answers[args.test:], state["threshold"])
    tmp = run / "predictions.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as stream:
        for plot, detections in zip(test, answers, strict=True):
            events = [reading(row) for row in detections if row[SCORE] >= state["threshold"]]
            row = dict(seed=plot.seed, path=plot.path.relative_to(DATA).as_posix(), events=events)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    os.replace(tmp, run / "predictions.jsonl")
    write_json(run / "test.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="pilot")
    parser.add_argument("--paired", default="pilot_no_y")
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--val", type=int, default=100)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", required=True)
    train(parser.parse_args())
