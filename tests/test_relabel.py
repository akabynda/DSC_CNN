"""Replay a small legacy corpus without drawing real benchmark data."""
import csv
import io
import json

import numpy as np
import pytest

from cnn_reader import relabel as replay
from cnn_reader import synthesis as gen
from cnn_reader.corpus import GeometrySet
from cnn_reader.dataset_audit import check_split
from . import test_corpus as fixtures
from .test_corpus import fake_render


def _sample(job, *, visibility):
    item = fake_render(job)
    if "error" in item:
        return item
    rec = json.loads(item["record"])
    rec["config_sha256"] = "test-config"
    if visibility:
        rec["image"]["visibility"] = "opaque-blocks-v1"
        rec["image"]["uniform"] = False
    if visibility and item["csv"]:
        row = next(csv.DictReader(io.StringIO(item["csv"]), gen.COLUMNS))
        pts = rec["curves"][0]["events"][0]["reference"]["points"]
        for key, point in pts.items():
            hidden = (item["seed"], key) in ((101, "peak"), (103, "end"))
            point.update(hidden=hidden, in_break=None, in_recording=True)
            row[key + "_hidden"] = hidden
        out = io.StringIO(newline="")
        csv.DictWriter(out, gen.COLUMNS).writerow(row)
        item["csv"] = out.getvalue()
    item["record"] = json.dumps(rec)
    return item


@pytest.fixture
def replay_set(monkeypatch, tmp_path):
    source, output = tmp_path / "source", tmp_path / "target"
    rendered = []

    class Pool(fixtures.InlinePool):
        def map(self, fn, seeds, *, buffersize):
            assert 0 < buffersize <= 48
            return map(fn, seeds)

    def render(job):
        rendered.append(job[0])
        return _sample(job, visibility=True)

    monkeypatch.setattr(gen, "versions", lambda: {"generator": "test"})
    with monkeypatch.context() as old:
        old.setattr(gen, "ProcessPoolExecutor", fixtures.InlinePool)
        old.setattr(gen, "COLUMNS", [k for k in gen.COLUMNS if k not in replay.FLAGS])

        old.setattr(fixtures, "fake_render", lambda job: _sample(job, visibility=False))
        gen.generate(source, fixtures.plan(), 1)
    monkeypatch.setattr(replay, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(gen, "render", render)
    return source, output, rendered


def test_replay_preserves_successes_failures_images_and_source_on_resume(replay_set):
    source, output, rendered = replay_set
    original = {p: gen.digest(p) for p in source.rglob("*") if p.is_file()}
    replay.relabel(source, output, 2, stop_after=1)
    assert rendered == [101, 102]
    assert not (output / "train/manifest.json").exists()
    replay.relabel(source, output, 2, splits=["train"])
    assert rendered == [101, 102, 103]
    assert not (output / "test").exists()
    replay.relabel(source, output, 2)
    replay.relabel(source, output, 2)
    assert rendered == [101, 102, 103, 900, 901]
    assert original == {p: gen.digest(p) for p in source.rglob("*") if p.is_file()}
    for path in source.rglob("*"):
        if path.name in ("rgb.zip", "failed.jsonl") or path.suffix == ".png":
            new = output / path.relative_to(source)
            assert not new.samefile(path) and gen.digest(new) == gen.digest(path)
    assert not list((output / "train").glob("*/originals"))
    assert [p.seed for p in GeometrySet(output / "test").plots()] == [900, 901]
    with np.load(output / "train/0000000/targets.npz") as cached:
        assert cached["ignored"].tolist() == [1]
        assert cached["hidden"].tolist() == [[True, False, False]]
    with np.load(output / "train/0000002/targets.npz") as cached:
        assert cached["present"].tolist() == [1]
        assert cached["boundary_valid"].tolist() == [0]
        assert cached["area_valid"].tolist() == [0]
        assert cached["endpoint_valid"].tolist() == [[True, False]]
        assert "occluded" not in cached and "covered" not in cached
    with_split = GeometrySet(output / "train")
    try:
        _, batch = with_split.batch([0, 1, 2])
        assert batch["endpoint_valid"].tolist() == [[[False, False]], [[False, False]], [[True, False]]]
    finally:
        with_split.close()
    desc = json.loads((output / "dataset.json").read_bytes())
    assert desc["relabel"]["dataset"] == gen.digest(source / "dataset.json")
    assert desc["relabel"]["splits"]["test"] == gen.digest(source / "test/manifest.json")
    seen = set()
    train = check_split(output / "train", desc["plan"], seen)
    test = check_split(output / "test", desc["plan"], seen)
    assert (train["events"], train["anchors"], train["pairs"], train["failed"]) == (2, 1, 0, 1)
    assert train["single_boundaries"] == 1
    assert (test["events"], test["anchors"], test["pairs"], test.get("failed", 0)) == (2, 2, 2, 0)
    with pytest.raises(ValueError, match="configuration"):
        gen.prepare(output, fixtures.plan())


@pytest.mark.parametrize("change", ["error", "sha256", "rgb", "config_sha256", "selected_extra", "csv"])
def test_replay_refuses_changed_examples_without_publishing(replay_set, monkeypatch, change):
    source, output, _ = replay_set
    render = gen.render

    def changed(job):
        item = render(job)
        rec = json.loads(item["record"])
        if change == "sha256":
            rec["image"]["sha256"] = "wrong"
        elif change == "rgb":
            item["rgb"] = b"bad"
        elif change == "error":
            item["error"] = "render failed"
        elif change == "csv":
            item["csv"] = item["csv"].replace("101,", "104,", 1)
        else:
            rec[change] = "changed"
        item["record"] = json.dumps(rec)
        return item

    monkeypatch.setattr(gen, "render", changed)
    with pytest.raises(ValueError, match="Replay"):
        replay.relabel(source, output, 1)
    assert not list((output / "train").iterdir())


def test_replay_can_add_mapped_events_without_relaxing_primary_checks(replay_set, monkeypatch):
    source, output, _ = replay_set
    render = gen.render

    def add_copy(job):
        item = render(job)
        if job[0] != 103:
            return item
        rec = json.loads(item["record"])
        rec["image"]["appearances"] = gen.APPEARANCE_POLICY
        rec["appearances"] = [dict(rec["curves"][0], index=1)]
        item["record"] = json.dumps(rec)
        row = next(csv.DictReader(io.StringIO(item["csv"]), gen.COLUMNS))
        repeated = io.StringIO(newline="")
        csv.DictWriter(repeated, gen.COLUMNS).writerow(dict(row, curve=1))
        item["csv"] += repeated.getvalue()
        return item

    monkeypatch.setattr(gen, "render", add_copy)
    replay.relabel(source, output, 1, splits=["train"])
    with np.load(output / "train/0000002/targets.npz") as cached:
        assert cached["present"].tolist() == [1, 1]
        assert cached["curve"].tolist() == [0, 1]
        assert cached["endpoint_valid"].tolist() == [[True, False], [True, False]]
    audit = check_split(output / "train", fixtures.plan(), set())
    assert audit["additional_events"] == 1
    assert audit["events"] == 3
    assert audit["single_boundaries"] == 2


def test_replay_rejects_mixed_versions_paths_and_corruption(replay_set, monkeypatch):
    source, output, _ = replay_set
    for other in (source, source / "inside", source.parent):
        with pytest.raises(ValueError, match="separate"):
            replay.relabel(source, other, 1)
    with pytest.raises(ValueError, match="distinct"):
        replay.relabel(source, output, 1, splits=["train", "train"])
    replay.relabel(source, output, 1, splits=["test"])
    with monkeypatch.context() as changed:
        changed.setattr(gen, "versions", lambda: {"generator": "new-version"})
        with pytest.raises(ValueError, match="changed"):
            replay.relabel(source, output, 1)
    image = output / "test/0000000/originals/900.png"
    image.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        replay.relabel(source, output, 1, splits=["test"])
    (source / "train/0000000/failed.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt shard"):
        replay.relabel(source, output, 1, splits=["train"])


def test_missing_visibility_does_not_pass_for_a_visible_point(replay_set, monkeypatch):
    source, output, _ = replay_set
    monkeypatch.setattr(gen, "render", lambda job: _sample(job, visibility=False))
    with pytest.raises(ValueError, match="visibility"):
        replay.relabel(source, output, 1)
    assert not list((output / "train").iterdir())
