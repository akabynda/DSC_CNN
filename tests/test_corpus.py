"""Reproduce the geometry corpus from tiny in-memory records, including failed seeds."""
import csv
import hashlib
import io
import json
from concurrent.futures import Future
from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image

from cnn_reader import synthesis as gen
from cnn_reader.corpus import GeometrySet, IMAGE_SHAPE, LOSS_KEYS
from cnn_reader.dataset_audit import check_split, density
from .test_geometry import example


def plan():
    return dict(sampler_seed=57, extra_mutators=[0, 24], curves=[1, 15], events=[0, 8], shard_size=2,
                splits={"train": dict(first_seed=100, count=3), "test": dict(first_seed=900, count=2)})


def test_uniform_subset_covers_the_registry_and_respects_both_endpoints():
    settings = plan()
    draws = [gen.selection(settings, seed) for seed in range(500)]
    assert {len(keys) for keys in draws} == set(range(25))
    assert all(len(set(keys)) == len(keys) for keys in draws)
    assert {k for keys in draws for k in keys} == set(gen.MUTATORS) - set(gen.FIXED)
    assert gen.selection(settings, 57) == draws[57]
    gen.configure(settings)
    cfg = gen.BASE.only([*gen.FIXED, *draws[57]])
    assert set(cfg.on_keys()) == set(gen.FIXED) | set(draws[57])
    assert all(cfg.mutators[key]["p"] == 1 for key in cfg.on_keys())
    assert tuple(cfg.mutators["event-number"]["count"]) == (0, 8)
    assert tuple(cfg.mutators["curve-count"]["count"]) == (1, 15)


def fake_render(job):
    seed, save = job
    keys = gen.selection(plan(), seed)
    if seed == 100:
        return dict(seed=seed, keys=keys, error="no room")
    rec, row = example(seed)
    rec.update(selected_extra=keys, applied_keys=[*keys, *gen.FIXED], n_curves=1)
    rec["curves"][0]["n_events"] = 1
    name = f"originals/{seed}.png"
    rec["path"] = row["path"] = name
    image = Image.new("RGB", (100, 100), (seed % 256, 21, 33))
    raw = io.BytesIO()
    image.save(raw, format="PNG")
    rec["image"]["sha256"] = hashlib.sha256(raw.getvalue()).hexdigest()
    labels = io.StringIO(newline="")
    if seed == 102:
        rec["curves"][0].update(n_events=0, events=[])
    else:
        csv.DictWriter(labels, gen.COLUMNS).writerow(row)
    return dict(seed=seed, path=name, warnings=seed == 103, csv=labels.getvalue(), record=json.dumps(rec),
                original=raw.getvalue() if save else None, rgb=image.resize(IMAGE_SHAPE[1::-1]).tobytes())


class InlinePool:
    def __init__(self, *args, **kwargs):
        self.jobs = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, worker, job):
        self.jobs.append(job)
        future = Future()
        future.set_result(fake_render(job))
        return future


def test_job_queue_replaces_failures_and_stops_at_exact_target():
    pool = InlinePool()
    items = list(gen.ordered_results(pool, 100, 120, False, 2, 32))
    assert [i["seed"] for i in items] == [100, 101, 102]
    assert pool.jobs == [(100, False), (101, False), (102, False)]
    with pytest.raises(RuntimeError, match="seed range"):
        list(gen.ordered_results(pool, 100, 101, True, 1, 1))


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(gen, "versions", lambda: {"generator": "test"})
    folder = tmp_path / "set"
    gen.generate(folder, plan(), 1, stop_after=1)
    assert not (folder / "train/manifest.json").exists()
    first = (folder / "train/0000000/shard.json").read_bytes()
    assert json.loads(first)["failed"] == 1
    gen.generate(folder, plan(), 1)
    assert (folder / "train/0000000/shard.json").read_bytes() == first
    return folder


def test_batch_order_empty_records_and_no_calibration_in_training(corpus):
    split = GeometrySet(corpus / "train")
    assert len(split) == 3 and split.area_baseline == pytest.approx(0.0068)
    assert [p.seed for p in split.plots()] == [101, 102, 103]
    rgb, targets = split.batch([2, 1, 0])
    assert rgb.dtype == torch.uint8 and tuple(rgb.shape) == (3, *IMAGE_SHAPE)
    assert rgb[:, 0, 0, 0].tolist() == [103, 102, 101]
    assert targets["present"].tolist() == [[1], [0], [1]]
    np.testing.assert_allclose(targets["boundaries"][2, 0], [[0.205, 0.62], [0.495, 0.48]])
    assert targets["curve"].dtype == torch.int64 and set(targets) == set(LOSS_KEYS)
    assert not ({"dH", "mass_mg", "temperature", "x_ticks", "y_ticks"} & targets.keys())
    assert split.batch([1])[1]["present"].tolist() == [[0]]
    split.close()
    assert not list((corpus / "train").glob("*/originals"))


def test_resume_rejects_changed_settings_and_corrupted_cache(corpus):
    changed = deepcopy(plan())
    changed["extra_mutators"] = [5, 6]
    with pytest.raises(ValueError, match="configuration"):
        gen.generate(corpus, changed, 1)
    (corpus / "train/0000000/rgb.zip").write_bytes(b"partial")
    with pytest.raises(ValueError, match="Content mismatch"):
        GeometrySet(corpus / "train")
    with pytest.raises(ValueError, match="Corrupt shard"):
        gen.generate(corpus, plan(), 1, splits=["train"])


def test_test_original_digest_checked_on_evaluation_and_resume(corpus):
    test = GeometrySet(corpus / "test")
    assert [p.seed for p in test.plots()] == [900, 901]
    (corpus / "test/0000000/originals/900.png").write_bytes(b"wrong image")
    with pytest.raises(ValueError, match="digest"):
        test.plots()
    with pytest.raises(ValueError, match="digest"):
        gen.generate(corpus, plan(), 1, splits=["test"])


def test_disjoint_replacement_budgets_are_mandatory(tmp_path):
    settings = plan()
    settings["splits"]["test"]["first_seed"] = 122
    with pytest.raises(ValueError, match="overlapping"):
        gen.prepare(tmp_path / "data", settings)


def test_audit_partitions_and_reject_duplicate_pixels(corpus):
    seen = set()
    tr = check_split(corpus / "train", plan(), seen)
    assert (tr["plots"], tr["empty_plots"], tr["failed"], tr["usable_areas"]) == (3, 1, 1, 2)
    assert tr["pairs"] == tr["covered_pairs"] == 2
    assert sum(tr["histograms"]["attempted_extras"].values()) == 4
    assert sum(tr["histograms"]["extras"].values()) == 3
    info = check_split(corpus / "test", plan(), seen)
    assert info["max_temperature_error_K"] < 1e-10
    with pytest.raises(ValueError, match="Duplicate"):
        check_split(corpus / "train", plan(), seen)


def test_collision_and_local_suppression_counts():
    assert density(np.array([.1, .1, .107, .3]), np.array([.5, .5, .5, .5])) == (1, 2)


def test_audit_checks_realized_curve_and_event_counts(corpus):
    settings = plan()
    settings["curves"] = [2, 15]
    with pytest.raises(ValueError, match="curve count"):
        check_split(corpus / "train", settings, set())
    settings = plan()
    settings["events"] = [1, 8]
    with pytest.raises(ValueError, match="event count"):
        check_split(corpus / "train", settings, set())


@pytest.mark.parametrize("seed", [100, 101])
def test_audit_rejects_repeated_attempts_even_with_valid_file_hashes(corpus, seed):
    root = corpus / "train"
    part = root / "0000000"
    path = part / "failed.jsonl"
    with path.open("a", encoding="utf-8") as file:
        print(json.dumps(dict(seed=seed, keys=gen.selection(plan(), seed), error="")), file=file)
    meta = json.loads((part / "shard.json").read_bytes())
    meta["sha256"]["failed.jsonl"] = gen.digest(path)
    gen.save_json(part / "shard.json", meta)
    manifest = json.loads((root / "manifest.json").read_bytes())
    manifest["parts"][0]["sha256"] = gen.digest(part / "shard.json")
    gen.save_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Repeated"):
        check_split(root, plan(), set())
