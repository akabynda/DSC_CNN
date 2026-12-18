"""Replay successful dscgen seeds and publish visibility labels beside an unchanged source dataset."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from filelock import FileLock

from . import synthesis as gen
from .geometry import VISIBILITY_POLICY, includes_appearances

FILES = ("plots.jsonl", "labels.csv", "targets.npz", "rgb.zip", "failed.jsonl")
FLAGS = {f"{p}_hidden" for p in ("peak", "tg", "onset", "start", "end", "left", "right")}


def _code_digest():
    """Include uncommitted generator edits and the reader that constructs the loss masks."""
    root = gen.ROOT / "dsc-read-bench"
    files = [root / "generator.py", Path(gen.__file__), Path(__file__), Path(__file__).with_name("geometry.py")]
    files += [p for p in (root / "dscgen").rglob("*.py") if "tests" not in p.parts]
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.relative_to(gen.ROOT).as_posix().encode())
        h.update(gen.digest(path).encode())
    return h.hexdigest()


def _description(source):
    base = json.loads((source / "dataset.json").read_bytes())
    if (base["format"] != gen.FORMAT or "relabel" in base or base["fixed"] != list(gen.FIXED)
            or base["extras"] != list(gen.EXTRAS) or base["shape"] != [4 * gen.MAP_H, 4 * gen.MAP_W, 3]):
        raise ValueError(f"Incompatible source dataset at {source}")
    if not FLAGS.issubset(gen.COLUMNS):
        raise ValueError("The generator must export hidden point labels")
    splits = base["plan"]["splits"]
    if not splits or set(splits) - {"train", "val", "test"}:
        raise ValueError("Expected named geometry splits")
    provenance = dict(dataset=gen.digest(source / "dataset.json"), versions=base["versions"],
                      splits={s: gen.digest(source / s / "manifest.json") for s in splits},
                      code_sha256=_code_digest())
    return {**base, "versions": gen.versions(), "visibility": VISIBILITY_POLICY,
            "appearances": gen.APPEARANCE_POLICY, "relabel": provenance}


def _check_files(path, meta):
    for name in FILES:
        if gen.digest(path / name) != meta["sha256"][name]:
            raise ValueError(f"Corrupt shard at {path / name}")


def _check_masks(path):
    with np.load(path / "targets.npz", allow_pickle=False) as t:
        n = len(t["present"])
        if (not {"hidden", "ignored", "visibility_known", "endpoint_valid"}.issubset(t.files) or "occluded" in t
                or t["hidden"].shape != (n, 3) or t["endpoint_valid"].shape != (n, 2)
                or t["ignored"].shape != (n,) or t["visibility_known"].shape != (n,)
                or not t["visibility_known"].all()):
            raise ValueError(f"Missing visibility targets in {path}")


def _parts(source, path, desc):
    """Verify source identities and the published prefix before submitting any work."""
    split = path.name
    src = source / split
    source_info = desc["relabel"]
    raw = (src / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source_info["splits"][split]:
        raise ValueError(f"Source manifest changed at {src}")
    manifest = json.loads(raw)
    plan = desc["plan"]
    spec = plan["splits"][split]
    total, size = spec["count"], plan["shard_size"]
    names = [f"{i:07d}" for i in range(0, total, size)]
    if (manifest["format"] != gen.FORMAT or manifest["split"] != split or manifest["count"] != total
            or manifest["dataset"] != source_info["dataset"] or [p["name"] for p in manifest["parts"]] != names):
        raise ValueError(f"Wrong source manifest at {src}")
    finished, pending = [], []
    expected = spec["first_seed"]
    for part in manifest["parts"]:
        old, dest = src / part["name"], path / part["name"]
        if gen.digest(old / "shard.json") != part["sha256"]:
            raise ValueError(f"Wrong source shard digest at {old}")
        old_meta = json.loads((old / "shard.json").read_bytes())
        _check_files(old, old_meta)
        if old_meta["first_seed"] != expected or old_meta["written"] != min(size, total - int(part["name"])):
            raise ValueError(f"Unexpected source shard at {old}")
        expected = old_meta["next_seed"]
        if not dest.exists():
            pending.append((old, dest, old_meta, part["sha256"]))
            continue
        meta = json.loads((dest / "shard.json").read_bytes())
        if (pending or meta["source"] != part["sha256"] or meta["dataset"] != gen.digest(path.parent / "dataset.json")
                or any(meta["sha256"][f] != old_meta["sha256"][f] for f in ("rgb.zip", "failed.jsonl"))):
            raise ValueError(f"Incompatible replay shard at {dest}")
        _check_files(dest, meta)
        _check_masks(dest)
        if split == "test":
            with (dest / "plots.jsonl").open(encoding="utf-8") as records:
                for rec in map(json.loads, records):
                    gen.check_original(dest, rec)
        finished.append(dict(name=dest.name, sha256=gen.digest(dest / "shard.json")))
    if (path / "manifest.json").exists():
        existing = json.loads((path / "manifest.json").read_bytes())
        if pending or existing != {**manifest, "dataset": gen.digest(path.parent / "dataset.json"), "parts": finished}:
            raise ValueError(f"Inconsistent replay manifest at {path}")
    return finished, pending


def _jobs(pending):
    """Old target offsets enumerate successful seeds only, including plots with no events."""
    for old, _, meta, _ in pending:
        with np.load(old / "targets.npz", allow_pickle=False) as targets:
            seeds = targets["seeds"].tolist()
        if (len(seeds) != meta["written"] or seeds != sorted(set(seeds))
                or seeds[0] < meta["first_seed"] or seeds[-1] != meta["next_seed"] - 1):
            raise ValueError(f"Inconsistent seed list at {old}")
        yield from seeds


def _render(seed):
    item = gen.render((seed, False))
    if "error" in item:
        raise ValueError(f"Replay failed at seed {seed}: {item['error']}")
    return item["record"], item["csv"], hashlib.sha256(item["rgb"]).digest()


def _check_scene(plan, old, new, archive, rgb_hash):
    seed = old["seed"]
    if new["image"].get("visibility") != VISIBILITY_POLICY:
        raise ValueError(f"Missing current visibility policy at seed {seed}")
    if (any(new[k] != old[k] for k in ("seed", "path", "config_sha256", "selected_extra", "applied_keys"))
            or old["selected_extra"] != gen.selection(plan, seed)
            or new["image"]["sha256"] != old["image"]["sha256"]
            or hashlib.sha256(archive.read(str(seed))).digest() != rgb_hash):
        raise ValueError(f"Replay changed configuration or pixels at seed {seed}")


def _additional_rows(old, new):
    """Only newly declared appearance IDs may add rows to an archived physical table."""
    if includes_appearances(old):
        return set()
    extra = set()
    for panel in [new, *new.get("panels", ())]:
        for curve in panel.get("appearances", ()):
            if curve["index"] < panel["n_curves"]:
                raise ValueError(f"Replay reused an original curve at seed {new['seed']}")
            extra.add((curve["panel"], curve["index"]))
    return extra


def _write_labels(old, folder, plan, results, originals):
    if originals:
        (folder / "originals").mkdir()
    with (old / "plots.jsonl").open(encoding="utf-8") as records, \
            (old / "labels.csv").open(encoding="utf-8", newline="") as previous, \
            zipfile.ZipFile(old / "rgb.zip") as archive, \
            (folder / "plots.jsonl").open("w", encoding="utf-8") as plots, \
            (folder / "labels.csv").open("w", encoding="utf-8", newline="") as labels:
        rows = csv.DictReader(previous)
        fields = set(rows.fieldnames or ())
        if not {"seed", "panel", "curve", "branch", "event_number", "event_index"} <= fields <= set(gen.COLUMNS):
            raise ValueError(f"Incompatible CSV columns at {old}")
        csv.DictWriter(labels, gen.COLUMNS).writeheader()
        count = added = 0
        for rec in map(json.loads, records):
            new, table, rgb = next(results)
            current = json.loads(new)
            _check_scene(plan, rec, current, archive, rgb)
            extra = _additional_rows(rec, current)
            for row in csv.DictReader(io.StringIO(table), gen.COLUMNS):
                if (int(row["panel"]), int(row["curve"])) in extra:
                    added += 1
                    continue
                original = next(rows, None)
                if original is None or any(row[k] != original[k] for k in fields):
                    raise ValueError(f"Replay changed event labels at seed {rec['seed']}")
            if originals:
                name = Path(rec["path"])
                if name.is_absolute() or name.parent != Path("originals"):
                    raise ValueError(f"Unexpected original image path {name}")
                shutil.copyfile(old / name, folder / name)
            print(new, file=plots)
            labels.write(table)
            count += 1
        if next(rows, None) is not None:
            raise ValueError(f"Missing replay events at {old}")
    return count, added


def _publish(job, plan, results, dataset):
    old, dest, meta, source_hash = job
    with tempfile.TemporaryDirectory(prefix=".building-", dir=dest.parent) as tmp:
        folder = Path(tmp)
        count, added = _write_labels(old, folder, plan, results, dest.parent.name == "test")
        if count != meta["written"]:
            raise ValueError(f"Unexpected number of plots at {old}")
        summary = gen.index_targets(folder)
        _check_masks(folder)
        if summary["events"] != meta["events"] + added or summary["empty"] != meta["empty"]:
            raise ValueError(f"Replay changed event counts at {old}")
        for name in ("failed.jsonl", "rgb.zip"):
            shutil.copyfile(old / name, folder / name)
            if gen.digest(folder / name) != meta["sha256"][name]:
                raise ValueError(f"Copy mismatch for {old / name}")
        hashes = {name: gen.digest(folder / name) for name in FILES}
        gen.save_json(folder / "shard.json", {**meta, **summary, "source": source_hash,
                                              "dataset": dataset, "sha256": hashes})
        folder.rename(dest)
    return summary


def relabel(source, output, workers, *, splits=None, stop_after=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Use separate source and output directories")
    if workers < 1 or stop_after is not None and stop_after < 1:
        raise ValueError("Expected a positive worker and shard count")
    desc = _description(source)
    plan = desc["plan"]
    selected = list(plan["splits"] if splits is None else splits)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= plan["splits"].keys():
        raise ValueError("Select distinct source splits")
    output.parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(output) + ".setup.lock", timeout=30):
        output.mkdir(exist_ok=True)
        record = output / "dataset.json"
        if record.exists():
            if json.loads(record.read_bytes()) != desc:
                raise ValueError(f"Replay source, configuration or code changed at {output}")
        elif any(output.iterdir()):
            raise FileExistsError(output)
        else:
            gen.save_json(record, desc)
        dataset = gen.digest(record)
    made = 0
    start = time.monotonic()
    with ExitStack() as stack:
        for split in selected:
            stack.enter_context(FileLock(output / f"{split}.lock", timeout=0))
        pool = stack.enter_context(ProcessPoolExecutor(workers, initializer=gen.configure, initargs=(plan,)))
        for split in selected:
            path = output / split
            if path.resolve().parent != output:
                raise ValueError(f"Unexpected output path at {path}")
            path.mkdir(exist_ok=True)
            parts, pending = _parts(source, path, desc)
            jobs = pending if stop_after is None else pending[:stop_after-made]
            results = pool.map(_render, _jobs(jobs), buffersize=24 * workers)
            total = plan["splits"][split]["count"]
            for job in jobs:
                summary = _publish(job, plan, results, dataset)
                dest = job[1]
                parts.append(dict(name=dest.name, sha256=gen.digest(dest / "shard.json")))
                made += 1
                done = int(dest.name) + job[2]["written"]
                print(f"{split} {done}/{total} events={summary['events']} anchors={summary['anchors']} "
                      f"pairs={summary['pairs']} elapsed={time.monotonic()-start:.1f}s", flush=True)
            if len(jobs) == len(pending) and not (path / "manifest.json").exists():
                gen.save_json(path / "manifest.json", dict(format=gen.FORMAT, split=split, count=total,
                                                            dataset=dataset, parts=parts))
            if stop_after and made >= stop_after:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--splits", nargs="+")
    parser.add_argument("--stop-after", type=int, help="Stop after writing this many new shards")
    args = parser.parse_args()
    relabel(args.source, args.output, args.workers, splits=args.splits, stop_after=args.stop_after)
