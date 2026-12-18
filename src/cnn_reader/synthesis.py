"""Reproducible, bounded-memory dscgen sampling for the geometry experiment."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from filelock import FileLock
from PIL import Image

from .common import MAP_H, MAP_W, ROOT
from .geometry import APPEARANCE_POLICY, VISIBILITY_POLICY, check_original, iter_plots

sys.path.insert(0, str(ROOT / "dsc-read-bench"))
from dscgen import MUTATORS, PlotFailed, labels, load, make_plot
from dscgen.appearances import POLICY
from dscgen.generate import versions

FIXED = ("curve-count", "event-number")
EXTRAS = tuple(k for k in MUTATORS if k not in FIXED)
COLUMNS = labels.columns(MUTATORS)
record = partial(labels.record, include_appearances=True)
rows = partial(labels.rows, include_appearances=True)
FORMAT = 1


def selection(plan, seed):
    """Choose a uniform subset size, then sample that many keys without replacement."""
    rng = np.random.default_rng([seed, plan["sampler_seed"]])
    lo, hi = plan["extra_mutators"]
    count = int(rng.integers(lo, hi + 1))
    return [EXTRAS[i] for i in sorted(rng.choice(len(EXTRAS), count, replace=False))]


def configure(plan):
    global BASE, PLAN
    PLAN = plan
    BASE = load().update({"mutators": {k: {"p": 1.0} for k in MUTATORS}})
    BASE = BASE.set("curve-count", count=plan["curves"]).set("event-number", count=plan["events"])


def render(job):
    seed, save_original = job
    keys = selection(PLAN, seed)
    try:
        scene = make_plot(BASE.only([*FIXED, *keys]), seed, strict=False)
        name = f"originals/{seed}{scene.image.ext}"
        rec = record(scene, name)
        if (rec["image"].get("visibility") != VISIBILITY_POLICY
                or rec["image"].get("appearances") != APPEARANCE_POLICY
                or rec["image"].get("table") != "all"):
            raise ValueError(f"Unexpected generator label policy at seed {seed}")
        table = rows(scene, name, COLUMNS)
    except PlotFailed as exc:
        return dict(seed=seed, keys=keys, error=str(exc))
    rec["selected_extra"] = keys
    with Image.open(io.BytesIO(scene.output)) as img:
        rgb = img.convert("RGB").resize((4 * MAP_W, 4 * MAP_H), Image.BILINEAR).tobytes()
    buf = io.StringIO(newline="")
    csv.DictWriter(buf, COLUMNS).writerows(table)
    return dict(seed=seed, record=json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                csv=buf.getvalue(), rgb=rgb, original=scene.output if save_original else None,
                path=name, warnings=bool(rec["layout_warnings"]))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def index_targets(folder):
    """Run the exact CSV/JSON join, caching only geometry and ragged event offsets."""
    plots = list(iter_plots(folder, verify_originals=(folder / "originals").exists()))
    arrays = {k: np.concatenate([p.targets[k] for p in plots]) for k in plots[0].targets}
    sizes = [len(p.truth) for p in plots]
    np.savez(folder / "targets.npz", seeds=np.array([p.seed for p in plots]),
             offsets=np.cumsum([0, *sizes]), **arrays)
    return dict(events=sum(sizes), anchors=int(arrays["present"].sum()), empty=sizes.count(0),
                pairs=int((arrays["present"] * arrays["boundary_valid"]).sum()),
                areas=int((arrays["present"] * arrays["area_valid"]).sum()))


def write_shard(dest, results, start, count):
    """Publish a directory only after all images, failures and label checks are complete."""
    folder = Path(tempfile.mkdtemp(prefix=".building-", dir=dest.parent))
    seed, saved, warned = start, 0, 0
    with (folder / "plots.jsonl").open("w", encoding="utf-8") as plots, \
            (folder / "labels.csv").open("w", encoding="utf-8", newline="") as labels, \
            (folder / "failed.jsonl").open("w", encoding="utf-8") as errors, \
            zipfile.ZipFile(folder / "rgb.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as rasters:
        csv.DictWriter(labels, COLUMNS).writeheader()
        while saved < count:
            item = next(results)
            if item["seed"] != seed:
                raise ValueError(f"Unexpected seed {item['seed']}, expected {seed}")
            seed += 1
            if "error" in item:
                print(json.dumps(item, ensure_ascii=False), file=errors)
                continue
            labels.write(item["csv"])
            print(item["record"], file=plots)
            # ZipInfo's fixed timestamp keeps regenerated archives independent of wall time.
            entry = zipfile.ZipInfo(str(item["seed"]))
            rasters.writestr(entry, item["rgb"], compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
            if item["original"] is not None:
                (folder / "originals").mkdir(exist_ok=True)
                (folder / item["path"]).write_bytes(item["original"])
            saved += 1
            warned += item["warnings"]
    summary = index_targets(folder)
    hashes = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
    meta = dict(first_seed=start, next_seed=seed, written=count, failed=seed-start-count,
                warned=warned, **summary, sha256=hashes)
    save_json(folder / "shard.json", meta)
    folder.rename(dest)
    return meta


def prepare(folder, plan):
    if len(MUTATORS) != 123 or len(EXTRAS) != 121 or POLICY != APPEARANCE_POLICY:
        raise ValueError("Check pinned dscgen version and mutator registry")
    configure(plan)
    lo, hi = plan["extra_mutators"]
    if not 0 <= lo <= hi <= len(EXTRAS) or plan["shard_size"] < 1:
        raise ValueError("Invalid sample range or shard size")
    spans = []
    for spec in plan["splits"].values():
        a = spec["first_seed"]
        b = a + 10 * spec["count"]
        if not 0 <= a < b <= 2**32 or any(a < end and start < b for start, end in spans):
            raise ValueError("Invalid or overlapping seed ranges (including retry budgets)")
        spans.append((a, b))
    description = dict(format=FORMAT, plan=plan, fixed=list(FIXED), extras=list(EXTRAS), visibility=VISIBILITY_POLICY,
                       appearances=APPEARANCE_POLICY,
                       versions=versions(), shape=[MAP_H * 4, MAP_W * 4, 3])
    folder.mkdir(exist_ok=True, parents=True)
    provenance = folder / "dataset.json"
    if provenance.exists():
        if json.loads(provenance.read_text(encoding="utf-8")) != description:
            raise ValueError(f"Dataset configuration or generator changed in {folder}")
    elif any(folder.iterdir()):
        raise FileExistsError(folder)
    else:
        save_json(provenance, description)


def ordered_results(pool, start, end, keep_originals, needed, capacity):
    """Avoid speculative rendering past the last requested success, even on a short run."""
    pending = deque()
    try:
        while needed:
            while len(pending) < min(capacity, needed) and start < end:
                pending.append(pool.submit(render, (start, keep_originals)))
                start += 1
            if not pending:
                raise RuntimeError("Exhausted seed range, inspect failed.jsonl")
            item = pending.popleft().result()
            needed -= int("error" not in item)
            yield item
    finally:
        for future in pending:
            future.cancel()


def generate(folder, plan, workers, *, stop_after=None, splits=None):
    """Resume complete shards. Render workers never load a network or write files."""
    selected = list(plan["splits"]) if splits is None else list(splits)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= plan["splits"].keys():
        raise ValueError("Select distinct split names from the experiment")
    if workers < 1 or stop_after is not None and stop_after < 1:
        raise ValueError("Expected a positive worker and shard count")
    folder.parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(folder) + ".setup.lock", timeout=30):
        prepare(folder, plan)
    started = time.monotonic()
    made = 0
    with ExitStack() as stack:
        for split in selected:
            stack.enter_context(FileLock(folder / f"{split}.lock", timeout=0))
        pool = stack.enter_context(ProcessPoolExecutor(workers, initializer=configure, initargs=(plan,)))
        for split in selected:
            spec = plan["splits"][split]
            path = folder / split
            path.mkdir(exist_ok=True)
            seed, total = spec["first_seed"], spec["count"]
            budget = seed + 10 * total
            parts, stream = [], None
            for offset in range(0, total, plan["shard_size"]):
                count = min(plan["shard_size"], total - offset)
                dest = path / f"{offset:07d}"
                if dest.exists():
                    if stream is not None:
                        raise ValueError(f"Discontinuous dataset at {dest}")
                    meta = json.loads((dest / "shard.json").read_text(encoding="utf-8"))
                    if meta["first_seed"] != seed or meta["written"] != count:
                        raise ValueError(f"Inconsistent shard at {dest}")
                    for name, value in meta["sha256"].items():
                        if digest(dest / name) != value:
                            raise ValueError(f"Corrupt shard at {dest / name}")
                    if split == "test":
                        with (dest / "plots.jsonl").open(encoding="utf-8") as plots:
                            for rec in map(json.loads, plots):
                                check_original(dest, rec)
                else:
                    if stream is None:
                        needed = total - offset
                        if stop_after:
                            needed = min(needed, (stop_after - made) * plan["shard_size"])
                        # Some insets take minutes to place. Let other cores continue
                        # drawing while retaining strictly ordered, bounded results.
                        stream = ordered_results(pool, seed, budget, split == "test", needed, 24 * workers)
                        stack.callback(stream.close)
                    meta = write_shard(dest, stream, seed, count)
                    made += 1
                    print(f"{split} {offset+count}/{total} events={meta['events']} failed={meta['failed']} "
                          f"warned={meta['warned']} elapsed={time.monotonic()-started:.1f}s", flush=True)
                parts.append(dict(name=dest.name, sha256=digest(dest / "shard.json")))
                seed = meta["next_seed"]
                if stop_after and made >= stop_after and offset + count < total:
                    return
            if stream is not None:
                stream.close()
            save_json(path / "manifest.json", dict(format=FORMAT, split=split, count=total,
                                                   dataset=digest(folder / "dataset.json"), parts=parts))
            if stop_after and made >= stop_after:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--splits", nargs="+", help="Generate only these splits")
    parser.add_argument("--stop-after", type=int, help="Stop after writing this many new shards")
    args = parser.parse_args()
    generate(args.output, yaml.safe_load(args.config.read_text(encoding="utf-8")), args.workers,
             stop_after=args.stop_after, splits=args.splits)
