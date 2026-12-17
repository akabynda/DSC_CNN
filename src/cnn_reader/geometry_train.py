"""Fit the image-only geometry map. Repeat the command with --resume after an interruption."""
import argparse
import csv
import json
import math
import os
import platform
import random
import time
from contextlib import closing, contextmanager
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from filelock import FileLock

from .common import DATA, ROOT
from .corpus import GeometrySet
from .geometry_metrics import evaluate, select_threshold
from .models import PointNet, find_points, point_loss, to_numpy_readings

CLIP = 20.0
WEIGHT_DECAY = 1e-4
INIT_SCALE = 1024


@contextmanager
def atomic(path, binary=False):
    """Keep the previous complete file until the new one has been closed successfully."""
    opts = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": ""}
    stream = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False, **opts)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        if os.path.exists(stream.name):
            os.unlink(stream.name)


def write_json(path, data):
    with atomic(path) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def write_predictions(path, plots, predictions, threshold):
    with atomic(path) as f:
        for plot, points in zip(plots, predictions, strict=True):
            keep = points["score"] >= threshold
            row = dict(seed=plot.seed, path=plot.path, digest=plot.digest, threshold=threshold,
                       predictions={k: v[keep].tolist() for k, v in points.items()})
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def split_points(out):
    """Decode a batch once, keeping an empty result for every plot without detections."""
    points = to_numpy_readings(find_points(out))
    for i in range(len(out["map"])):
        keep = points["plot"] == i
        one = {k: v[keep] for k, v in points.items()}
        one["plot"].fill(0)
        yield one


def run_epoch(net, data, batch, device, training=None):
    """Weight mean batch losses by batch size. Only training shuffles the plot indices."""
    net.train(training is not None)
    order = torch.randperm(len(data)) if net.training else torch.arange(len(data))
    sums, predictions = {}, []
    for indices in order.split(batch):
        rgb, labels = data.batch(indices.tolist())
        if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb) != len(indices):
            raise ValueError("Expected uint8 RGB images in BHWC order")
        if "x_ticks" in labels or "y_ticks" in labels:
            raise ValueError("Geometry targets cannot include shared ticks")
        image = 1 - rgb.to(device).permute(0, 3, 1, 2).float() / 255
        truth = {k: v.to(device) for k, v in labels.items()}
        with torch.set_grad_enabled(net.training):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = net({"image": image})
            loss, terms = point_loss(out, truth)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite geometry loss on plots {indices.tolist()}")
        for key, value in {"loss": loss, **terms}.items():
            sums[key] = sums.get(key, 0) + value.detach() * len(indices)
        if net.training:
            opt, scheduler, scaler = training
            opt.zero_grad(set_to_none=True)
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
        else:
            predictions.extend(split_points(out))
    return {k: v.item() / len(data) for k, v in sums.items()}, predictions


def rng_state(device):
    # Store NumPy's uint32 keys as plain integers for weights_only=True.
    kind, keys, *rest = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), *rest), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def publish(run, best, log):
    """Both files can be recovered from last.pt after a stop between atomic replacements."""
    if not log:
        return
    with atomic(run / "best.pt", binary=True) as f:
        torch.save(best, f)
    with atomic(run / "log.csv") as f:
        writer = csv.DictWriter(f, fieldnames=log[0])
        writer.writeheader()
        writer.writerows(log)


def fit(args, run, device, train_data, val_data):
    if not len(train_data) or not len(val_data):
        raise ValueError("Training and validation splits must be nonempty")
    steps = args.epochs * math.ceil(len(train_data) / args.batch)
    # For exactly ten steps the first OneCycle phase would have zero duration.
    pct = math.nextafter(0.1, 1.0) if steps == 10 else 0.1
    config = {k: v for k, v in vars(args).items() if k != "resume"}
    previous = json.loads((run / "config.json").read_bytes()) if args.resume else None
    if previous is not None and "map_scale" not in previous and args.map_scale == 1:
        del config["map_scale"]
    command = ["python", "-m", "cnn_reader.geometry_train"]
    for k, v in config.items():
        command.extend(["--" + k.replace("_", "-"), str(v)])
    config.update(model="PointNet", python=platform.python_version(), torch=str(torch.__version__),
                  numpy=np.__version__, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if device.type == "cuda" else None,
                  command=command, optimizer="AdamW", weight_decay=WEIGHT_DECAY, clip=CLIP, scheduler="OneCycleLR",
                  steps=steps, pct_start=pct, amp_initial_scale=INIT_SCALE if device.type == "cuda" else None,
                  train=len(train_data), val=len(val_data), train_fingerprint=train_data.fingerprint,
                  val_fingerprint=val_data.fingerprint, area_baseline=train_data.area_baseline)
    if args.resume:
        if previous != config:
            raise ValueError("Run settings, environment or geometry data changed")
    else:
        write_json(run / "config.json", config)

    plots = val_data.plots()
    net = PointNet() if args.map_scale == 1 else PointNet(map_scale=args.map_scale)
    net.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=pct)
    scaler = torch.amp.GradScaler("cuda", init_scale=INIT_SCALE, enabled=device.type == "cuda")
    best, log = None, []

    def checkpoint():
        # last.pt commits the whole epoch, including the independent best weights and CSV history.
        with atomic(run / "last.pt", binary=True) as f:
            torch.save(dict(config=config, epoch=len(log), log=log, best=best, model=net.state_dict(),
                            optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                            rng=rng_state(device)), f)

    if args.resume:
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if state["config"] != config or state["epoch"] != len(state["log"]):
            raise ValueError("Incompatible geometry checkpoint")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best, log = state["best"], state["log"]
        if "map_scale" not in config:
            # Legacy checkpoints predate visibility and scored every in-frame anchor.
            for entry in log:
                entry.setdefault("ignored_anchors", 0)
                entry.setdefault("ignored_predictions", 0)
        publish(run, best, log)
        restore_rng(state["rng"], device)
        del state
    else:
        checkpoint()
    print(f"Train {len(train_data)}, validation {len(val_data)}, starting after epoch {len(log)}", flush=True)
    for epoch in range(len(log) + 1, args.epochs + 1):
        start = time.monotonic()
        tr, _ = run_epoch(net, train_data, args.batch, device, (opt, scheduler, scaler))
        val, predictions = run_epoch(net, val_data, args.batch, device)
        threshold = select_threshold(plots, predictions)
        scores = evaluate(plots, predictions, threshold, area_baseline=config["area_baseline"])
        del predictions
        if best is None or val["loss"] < best["val_loss"]:
            weights = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
            best = dict(model=weights, epoch=epoch, threshold=threshold, val_loss=val["loss"])
        peak = torch.cuda.max_memory_reserved(device) // 2**20 if device.type == "cuda" else 0
        row = dict(epoch=epoch, seconds=round(time.monotonic() - start, 2), threshold=threshold,
                   peak_vram_mib=peak, **tr, **{"val_" + k: v for k, v in val.items()}, **scores)
        line = json.dumps(row, allow_nan=False)
        log.append(json.loads(line))
        checkpoint()
        publish(run, best, log)
        print(line, flush=True)

    net.load_state_dict(best["model"])
    return net, best["epoch"], best["threshold"], config["area_baseline"]


def train(args, *, device="cuda"):
    device = torch.device(device)
    if not args.name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Use a run name with letters, digits, underscores and hyphens")
    if min(args.epochs, args.batch) < 1 or not 0 < args.lr < math.inf or not 0 <= args.seed < 2**32:
        raise ValueError("Expected positive epochs, batch size and learning rate, and a uint32 seed")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Training geometry requires CUDA")
    run = ROOT / "runs" / args.name
    if args.resume:
        if not (run / "last.pt").is_file() or not (run / "config.json").is_file():
            raise ValueError("Resume requires an existing geometry checkpoint and config")
    run.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(run.parent / f"{args.name}.lock", timeout=0):
        if not args.resume and run.exists():
            raise FileExistsError(run)
        if (run / "test.json").exists():
            raise FileExistsError("This run has already evaluated its test split")
        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        folder = DATA / args.data
        with closing(GeometrySet(folder / "train")) as training, closing(GeometrySet(folder / "val")) as validation:
            if not args.resume:
                run.mkdir(exist_ok=False)
            net, epoch, threshold, baseline = fit(args, run, device, training, validation)
        del training, validation
        with closing(GeometrySet(folder / "test")) as test:
            if not len(test):
                raise ValueError("Test split must be nonempty")
            plots = test.plots()
            losses, predictions = run_epoch(net, test, args.batch, device)
        scores = evaluate(plots, predictions, threshold, area_baseline=baseline)
        report = dict(epoch=epoch, threshold=threshold, test_fingerprint=test.fingerprint,
                      losses=losses, geometry=scores)
        if args.map_scale != 1:
            report["native_geometry"] = evaluate(plots, predictions, threshold, area_baseline=baseline,
                                                map_scale=args.map_scale)
        write_predictions(run / "predictions.jsonl", plots, predictions, threshold)
        write_json(run / "test.json", report)
        print(json.dumps(report, allow_nan=False), flush=True)
        return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="geometry_mix")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map-scale", type=int, choices=(1, 2), default=1,
                        help="Output grid multiplier. Model selection always uses the 160 x 96 tolerance.")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
