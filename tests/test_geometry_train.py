"""Small CPU runs with real point losses, threshold selection and calibration, on synthetic plots."""
import csv
import json
import random

import numpy as np
import pytest
import torch

from cnn_reader import geometry_train as trainer
from cnn_reader.geometry import make_plot, pad_targets
from cnn_reader.models import TAG_SIZE

from .test_geometry import example


class TinyMap(torch.nn.Module):
    """One detection at x=0.35 and y=0.55 on a 4x4 map. Area worsens after each epoch."""

    def __init__(self, *, map_scale=1):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 10 + TAG_SIZE, 1, stride=4 // map_scale)
        self.dense = map_scale == 2
        self.register_buffer("steps", torch.tensor(0))

    def forward(self, inputs):
        assert inputs.keys() == {"image"}
        x = inputs["image"]
        assert x.is_contiguous(memory_format=torch.channels_last) and 0 <= x.min() <= x.max() <= 1
        if self.training:
            self.steps.add_(1)
            x = torch.nn.functional.dropout(x) * (random.random() + np.random.random())
        out = self.conv(x) * 0.001
        out[:, 0] -= 10
        if self.dense:
            # A 0.004 horizontal offset is inside the common gate but outside a 320-wide cell.
            out[:, 0, 3, 2] += 13
            out[:, 1] += 0.332
            out[:, 2] += 0.10
        else:
            out[:, 0, 1, 1] += 13
            out[:, 1] -= 0.10
            out[:, 2] += 0.30
        out[:, 7] += self.steps * 0.1 - 1.17
        out[:, 8] -= 1
        return {"map": out}


@pytest.fixture
def trial(tmp_path, monkeypatch):
    calls = []

    class SyntheticSet:
        area_baseline = 0.0068
        version = 1

        def __init__(self, path):
            self.split = path.name
            self.fingerprint = f"{self.split}-{self.version}"
            calls.append(("open", self.split))

        def __len__(self):
            return 3

        def close(self):
            calls.append(("close", self.split))

        def plot(self, i):
            seed = {"train": 10, "val": 20, "test": 30}[self.split] + i
            record, row = example(seed)
            return make_plot(record, [row])

        def plots(self):
            assert self.split in {"val", "test"}
            return tuple(self.plot(i) for i in range(len(self)))

        def batch(self, indices):
            calls.append((self.split, indices))
            images = torch.stack([torch.full((16, 16, 3), i * 50, dtype=torch.uint8) for i in indices])
            labels = pad_targets([self.plot(i) for i in indices])
            return images, {k: torch.from_numpy(v) for k, v in labels.items()}

    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    monkeypatch.setattr(trainer, "PointNet", TinyMap)
    monkeypatch.setattr(trainer, "GeometrySet", SyntheticSet)
    state, threads = trainer.rng_state(torch.device("cpu")), torch.get_num_threads()
    yield calls
    trainer.restore_rng(state, torch.device("cpu"))
    torch.set_num_threads(threads)


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)
    else:
        assert a == b


def test_cpu_resume_recovers_entire_epoch_and_evaluates_best_once(trial, tmp_path, monkeypatch):
    # Compare replay states exactly without oneDNN's variable CPU reduction order.
    monkeypatch.setattr(torch.backends.mkldnn, "enabled", False)
    args = trainer.parse_args(["--name", "full", "--epochs", "5", "--batch", "2"])
    expected = trainer.train(args, device="cpu")
    assert expected["epoch"] == 1 and expected["threshold"] == 0.05
    assert expected["geometry"]["f1"] == 1 and expected["geometry"]["dH_measured"] == 3
    assert [ids for split, ids in trial if split == "val"] == [[0, 1], [2]] * 5
    order = [ids for split, ids in trial if split == "train"]
    trial.clear()
    args.name = "interrupted"
    run = tmp_path / "runs" / args.name

    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "publish", interrupt)
        with pytest.raises(InterruptedError):
            trainer.train(args, device="cpu")
    assert ("open", "test") not in trial
    assert not (run / "best.pt").exists()
    assert torch.load(run / "last.pt", weights_only=True)["epoch"] == 1
    with pytest.raises(FileExistsError):
        trainer.train(args, device="cpu")
    args.resume = True
    with monkeypatch.context() as patch:
        patch.setattr(trainer.GeometrySet, "version", 2)
        with pytest.raises(ValueError, match="changed"):
            trainer.train(args, device="cpu")
    actual = trainer.train(args, device="cpu")
    assert actual == expected == json.loads((run / "test.json").read_text())
    assert [ids for split, ids in trial if split == "train"] == order
    assert trial[-6:] == [("close", "val"), ("close", "train"), ("open", "test"),
                          ("test", [0, 1]), ("test", [2]), ("close", "test")]
    assert trial.count(("open", "test")) == 1
    full = tmp_path / "runs" / "full"
    for key in ("best.pt", "last.pt"):
        a, b = [torch.load(root / key, weights_only=True) for root in (full, run)]
        if key == "last.pt":
            assert b["epoch"] == 5 and b["scheduler"]["last_epoch"] == 10
            for state in (a, b):
                del state["config"]["name"]
                del state["config"]["command"]
                for entry in state["log"]:
                    del entry["seconds"]
        assert_same(a, b)
    with (run / "log.csv").open(newline="") as f:
        log = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in log] == list(range(1, 6))
    assert min(log, key=lambda r: float(r["val_loss"]))["epoch"] == "1"
    rows = list(map(json.loads, (run / "predictions.jsonl").read_text().splitlines()))
    assert [r["seed"] for r in rows] == [30, 31, 32]
    assert all(r["predictions"]["plot"] == [0] for r in rows)
    assert all(r["predictions"]["log_area"][0] == pytest.approx(-0.97, abs=0.005) for r in rows)
    with pytest.raises(FileExistsError, match="already evaluated"):
        trainer.train(args, device="cpu")


def test_resume_before_visibility_adds_zero_exclusions_to_legacy_log(trial, tmp_path, monkeypatch):
    args = trainer.parse_args(["--name", "legacy", "--epochs", "2", "--batch", "2"])
    run = tmp_path / "runs" / args.name

    def interrupt(*args):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "publish", interrupt)
        with pytest.raises(InterruptedError):
            trainer.train(args, device="cpu")
    state = torch.load(run / "last.pt", weights_only=True)
    config = state["config"]
    del config["map_scale"], config["command"][-2:]
    del state["log"][0]["ignored_anchors"], state["log"][0]["ignored_predictions"]
    trainer.write_json(run / "config.json", config)
    torch.save(state, run / "last.pt")
    args.resume = True
    trainer.train(args, device="cpu")
    with (run / "log.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert all(r["ignored_anchors"] == r["ignored_predictions"] == "0" for r in rows)


def test_dense_trial_uses_common_selection_then_both_test_gates(trial, tmp_path):
    args = trainer.parse_args(["--name", "dense", "--epochs", "2", "--batch", "2", "--map-scale", "2"])
    result = trainer.train(args, device="cpu")
    assert result["geometry"]["f1"] == 1 and result["native_geometry"]["f1"] == 0
    assert trial.count(("open", "test")) == 1
    assert json.loads((tmp_path / "runs/dense/config.json").read_bytes())["map_scale"] == 2


def test_empty_prediction_and_local_indices():
    m = torch.zeros(3, 10 + TAG_SIZE, 4, 4)
    m[:, 0] = -100
    m[1, 0, 0, 0] = 100
    points = list(trainer.split_points({"map": m}))
    assert [p["plot"].tolist() for p in points] == [[], [0.0], []]
    assert points[0]["boundaries"].shape == (0, 2, 2)
    assert points[2]["tag"].shape == (0, TAG_SIZE)


def test_missing_shards_do_not_reserve_run_name(tmp_path, trial, monkeypatch):
    args = trainer.parse_args(["--name", "missing_data"])
    with monkeypatch.context() as patch:
        def missing(*_):
            raise FileNotFoundError("missing manifest")
        patch.setattr(trainer, "GeometrySet", missing)
        with pytest.raises(FileNotFoundError, match="missing manifest"):
            trainer.train(args, device="cpu")
    assert not (tmp_path / "runs" / args.name).exists()


def test_target_ticks_and_invalid_rgb_rejected(trial, tmp_path):
    data = trainer.GeometrySet(tmp_path / "val")
    data.batch = lambda ids: (torch.zeros(len(ids), 16, 16, 3, dtype=torch.uint8), {"x_ticks": torch.zeros(2)})
    with pytest.raises(ValueError, match="ticks"):
        trainer.run_epoch(TinyMap(), data, 2, torch.device("cpu"))
    data.batch = lambda ids: (torch.ones(len(ids), 16, 16, 4, dtype=torch.uint8), {})
    with pytest.raises(ValueError, match="RGB"):
        trainer.run_epoch(TinyMap(), data, 2, torch.device("cpu"))


def test_atomic_and_resume_errors(tmp_path, trial):
    path = tmp_path / "report.json"
    trainer.write_json(path, {"epoch": 1})
    with pytest.raises(ValueError):
        trainer.write_json(path, {"epoch": np.nan})
    assert json.loads(path.read_text()) == {"epoch": 1}
    assert not list(tmp_path.glob("*.tmp"))
    for argv in (["--name", "../bad"], ["--name", "bad", "--lr", "nan"], ["--name", "bad", "--batch", "0"],
                 ["--name", "missing", "--resume"]):
        with pytest.raises(ValueError):
            trainer.train(trainer.parse_args(argv), device="cpu")
    assert trial == []
