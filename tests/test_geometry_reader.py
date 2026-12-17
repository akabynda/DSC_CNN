"""PointNet on an affine panel, from raster and labels to unordered calibrated predictions."""
import numpy as np
import pytest
import torch
from PIL import Image

from cnn_reader import models
from cnn_reader.geometry import make_plot, pad_targets
from cnn_reader.geometry_reader import audit, batches, calibrate
from .test_event_nets import ideal_map
from .test_geometry import example, write_split


def test_geometry_batch_trains_without_ticks_and_masks_missing_targets(tmp_path):
    record, row = example()
    empty, _ = example(seed=8)
    empty["curves"] = []
    write_split(tmp_path, [record, empty], [row])
    for r in (record, empty):
        Image.new("RGB", (100, 100), "white").save(tmp_path / r["path"])
    inputs, t, plots = next(batches(tmp_path, 2))
    assert set(inputs) == {"image"} and inputs["image"].shape == (2, 3, 384, 640)
    assert t["present"].tolist() == [[1], [0]]
    assert [p.seed for p in plots] == [7, 8]
    m = torch.zeros(2, 10 + models.TAG_SIZE, 96, 160, requires_grad=True)
    _, terms = models.point_loss({"map": m}, t)
    assert "x_ticks" not in terms and "y_ticks" not in terms
    assert terms["area"] > 0 and terms["boundary"] > 0
    t["boundary_valid"].zero_()
    t["area_valid"].zero_()
    loss, terms = models.point_loss({"map": m}, t)
    assert terms["area"] == terms["boundary"] == 0
    loss.backward()
    assert torch.isfinite(m.grad).all()
    info = audit(tmp_path)
    assert info["empty_plots"] == info["areas"] == info["pairs"] == 1
    assert info["max_enthalpy_error_J_g"] < 1e-10
    assert info["max_temperature_error_K"] < 1e-10


def test_calibrate_uses_detected_points_and_area_without_copying_truth():
    plots = []
    for seed, step in [(7, False), (8, True)]:
        rec, row = example(seed=seed, step=step)
        plots.append(make_plot(rec, [row]))
    t = {k: torch.from_numpy(v) for k, v in pad_targets(plots).items()}
    m = ideal_map(t)
    m[1, 0, 95, 159] = 20  # extra local maximum far from either anchor
    d = models.to_numpy_readings(models.find_points({"map": m}))
    d["boundaries"] = d["boundaries"][:, ::-1]
    d["log_area"][0] += np.log10(2)
    answers = calibrate(plots, d)
    assert [p["seed"] if p else None for p in answers] == [7, 8, None]
    assert [p["type_id"] for p in answers[:2]] == [0, 2]
    for p in answers[:2]:
        assert p["event_row"] == 0
        assert p["center_C"] == pytest.approx(25)
        assert p["boundary_C"] == pytest.approx([40, 10])
    assert answers[0]["dH"] == pytest.approx(40)
    assert answers[1]["dH"] is None
    assert calibrate(plots, {k: v[:0] for k, v in d.items()}) == []


def test_geometry_rejects_mismatched_images_before_training(tmp_path):
    record, row = example()
    record["image"]["sha256"] = "0" * 64
    write_split(tmp_path, [record], [row])
    Image.new("RGB", (100, 100), "white").save(tmp_path / record["path"])
    with pytest.raises(ValueError, match="Wrong image digest"):
        next(batches(tmp_path, 1))
