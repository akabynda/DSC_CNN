"""Model plumbing: shapes, and decoding the ideal readings of a rendered plot back to its right answers."""
import numpy as np
import pandas as pd
import pytest
import torch

import common
import gen_data
import models
import render


@pytest.fixture
def labels(tmp_path, monkeypatch):
    """Labels of one rendered plot for each event, unit set and plot convention."""
    monkeypatch.setattr(gen_data, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    rows = []
    seed = 500
    for event in ("melting", "crystallization", "glass_transition"):
        for units in ("C_mW", "K_Wg"):
            for convention in ("exo_up", "exo_down"):
                seed += 1
                monkeypatch.setattr(gen_data, "factors", lambda s, e=event, u=units, c=convention: dict(
                    noise="medium", baseline="sloped", event=e, convention=c, units=u, style="report"))
                rows.append(gen_data.make_one(("t", seed)))
    (tmp_path / "data/t").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tmp_path / "data/t/labels.csv", index=False)
    return common.load_labels("t")


def ideal_readings(d):
    """What a perfect StructNet would output, built from the targets (logits of +-1 for the yes/no heads)."""
    t = [models.struct_targets(r) for r in d.itertuples()]
    get = lambda k: np.array([x[k] for x in t])  # noqa: E731
    return {"x_ticks": get("x_ticks"), "y_ticks": get("y_ticks"), "is_step": 2 * get("is_step") - 1,
            "visual_up": 2 * get("visual_up") - 1, "onset_frac": get("onset_frac"), "peak_frac": get("peak_frac"),
            "tg_frac": get("tg_frac"), "log_area": get("log_area") - models.LOG_AREA_CENTER}


def test_ideal_readings_decode_to_the_right_answers(labels):
    p = models.decode_struct(ideal_readings(labels), labels[common.ORACLE_COLUMNS])
    assert (p.type_id.to_numpy() == labels.type_id.to_numpy()).all()
    peak = labels.is_step == 0
    # The targets are float32 fractions; at about 300 K they hold 1e-3 K. The pass mark is 2 K.
    assert np.allclose(p.peak_C[peak], labels.peak_C[peak], atol=2e-3)
    assert np.allclose(p.onset_C[peak], labels.onset_C[peak], atol=2e-3)
    assert np.allclose(p.tg_C[~peak], labels.tg_C[~peak], atol=2e-3)
    assert np.allclose(p.dH[peak], labels.dH[peak], rtol=1e-3)
    errors = common.geometry_errors(labels, p)
    assert errors["shape_acc"] == 1 and errors["way_up_acc"] == 1 and errors["onset_frac_max_pct"] < 1e-3


def test_e2e_targets_decode_back(labels):
    t = [models.e2e_targets(r) for r in labels.itertuples()]
    get = lambda k: np.array([x[k] for x in t])  # noqa: E731
    p = models.decode_e2e({"type": np.eye(3)[get("type_id")], "onset": get("onset"), "peak": get("peak"),
                           "tg": get("tg"), "log_dH": get("log_dH")})
    peak = labels.is_step == 0
    assert np.allclose(p.peak_C[peak], labels.peak_C[peak]) and np.allclose(p.dH[peak], labels.dH[peak])
    assert np.allclose(p.tg_C[~peak], labels.tg_C[~peak]) and (p.type_id == labels.type_id).all()


def test_network_shapes_and_loss_are_finite(labels):
    net = models.StructNet()
    b = {"curve": torch.rand(2, 1, 256, 1024), "xstrip": torch.rand(2, 1, 88, 1024), "ystrip": torch.rand(2, 1, 512, 160)}
    o = net(b)
    assert o["x_ticks"].shape == (2, 2) and o["y_ticks"].shape == (2, 2)
    assert ((o["peak_frac"] >= 0) & (o["peak_frac"] <= 1)).all()
    t = torch.utils.data.default_collate([models.struct_targets(r) for r in labels.iloc[:2].itertuples()])
    t = {k: v.float() for k, v in t.items()}
    loss, _ = models.struct_loss(o, t)
    assert torch.isfinite(loss)
    e = models.E2ENet()(dict(image=torch.rand(2, 1, 400, 640)))
    assert e["type"].shape == (2, 3)


@pytest.mark.parametrize("style", render.STYLES)
def test_ticks_match_what_matplotlib_labels(tmp_path, monkeypatch, style):
    """Independent answer: first and last labeled ticks on the rendered axes, against the ones the labels assume."""
    monkeypatch.setattr(gen_data, "ROOT", tmp_path)
    seen = {}
    real_close = gen_data._capture_close

    def spy(fig):
        ax = fig.axes[0]
        for name, axis, lim in (("x", ax.xaxis, ax.get_xlim()), ("y", ax.yaxis, ax.get_ylim())):
            shown = [(t.get_loc(), t.label1.get_text()) for t in axis.get_major_ticks()
                     if lim[0] <= t.get_loc() <= lim[1] and t.label1.get_text()]
            seen[name] = shown[0], shown[-1]
        real_close(fig)

    monkeypatch.setattr(gen_data, "_capture_close", spy)
    for seed in range(600, 630):
        event = ("melting", "crystallization", "glass_transition")[seed % 3]
        units = render.UNITS[seed % 2]
        monkeypatch.setattr(gen_data, "factors", lambda s, e=event, u=units: dict(
            noise="medium", baseline="sloped", event=e, convention="exo_up", units=u, style=style))
        d = common.add_oracle(pd.DataFrame([gen_data.make_one(("t", seed))])).iloc[0]
        for name, a, b in (("x", d.x_a, d.x_b), ("y", d.y_a, d.y_b)):
            (loc_a, text_a), (loc_b, text_b) = seen[name]
            assert (loc_a, loc_b) == pytest.approx((a, b))
            # What is written is what the VLM reads
            assert float(text_a.replace("\u2212", "-")) == pytest.approx(a)
            assert float(text_b.replace("\u2212", "-")) == pytest.approx(b)


def test_image_fractions_still_give_the_right_answers(labels):
    d = common.in_image(labels)
    p = models.decode_struct(ideal_readings(d), d[common.ORACLE_COLUMNS])
    peak = d.is_step == 0
    assert np.allclose(p.peak_C[peak], d.peak_C[peak], atol=2e-3)
    assert np.allclose(p.tg_C[~peak], d.tg_C[~peak], atol=2e-3)
    assert np.allclose(p.dH[peak], d.dH[peak], rtol=1e-3)


def test_image_fractions_land_on_the_pixels_of_the_plot(tmp_path, monkeypatch):
    """Independent answer: the peak's lowest pixels and the tick marks, measured on the rendered picture."""
    monkeypatch.setattr(gen_data, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    monkeypatch.setattr(gen_data, "factors", lambda s: dict(
        noise="low", baseline="flat", event="melting", convention="exo_up", units="K_Wg", style="plain"))
    row = gen_data.make_one(("t", 321))
    (tmp_path / "data/t").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(tmp_path / "data/t/labels.csv", index=False)
    d = common.in_image(common.load_labels("t")).iloc[0]

    ink = common.load_ink(tmp_path / "data" / row["path"])
    left, right, top, bottom = common.find_axes(ink)
    inside = ink[top + 3:bottom - 2, left + 3:right - 2] > 0.5
    lowest = np.flatnonzero(inside.any(axis=1))[-1]
    peak_col = np.flatnonzero(inside[lowest]).mean() + left + 3 + 0.5
    assert peak_col == pytest.approx(d.peak_frac * d.W, abs=4)  # 4 px is about 0.4 K on this plot

    x_marks = np.flatnonzero(ink[bottom + 3] > 0.5)  # outward tick marks just below the bottom spine
    assert x_marks[0] + 0.5 == pytest.approx(d.f_a * d.W, abs=2)
    assert x_marks[-1] + 0.5 == pytest.approx(d.f_b * d.W, abs=2)
    y_marks = np.flatnonzero(ink[:, left - 3] > 0.5)  # just left of the left spine
    assert y_marks[-1] + 0.5 == pytest.approx((1 - d.g_a) * d.H, abs=2)
    assert y_marks[0] + 0.5 == pytest.approx((1 - d.g_b) * d.H, abs=2)


def test_direct_net_shapes_range_and_loss(labels):
    net = models.DirectNet()
    o = net({"image": torch.rand(2, 1, 384, 640)})
    assert o["x_ticks"].shape == (2, 2) and o["y_ticks"].shape == (2, 2)
    for k in ("onset_frac", "peak_frac", "tg_frac", "x_ticks", "y_ticks"):
        assert ((o[k] >= 0) & (o[k] <= 1)).all()
    d = common.in_image(labels)
    t = torch.utils.data.default_collate([models.struct_targets(r) for r in d.iloc[:2].itertuples()])
    t = {k: v.float() for k, v in t.items()}
    loss, _ = models.struct_loss(o, t)
    assert torch.isfinite(loss)
    loss.backward()
    assert net.project_x.score.weight.grad is not None


def test_attend_on_one_row_reports_that_row():
    w = torch.zeros(1, 1, 8, 5)
    w[:, :, 3, :] = 1.0  # all attention on row 3 of 8
    f = torch.arange(2 * 8 * 5, dtype=torch.float32).reshape(1, 2, 8, 5)
    pooled, center, spread = models.attend(w, f)
    assert np.allclose(center.numpy(), 3.5 / 8)
    assert np.allclose(spread.numpy(), 1e-3)  # the floor that keeps the square root differentiable
    assert np.allclose(pooled[0, 0].numpy(), f[0, :, 3, :].numpy())


def test_attend_on_two_rows_reports_their_mean_and_spread():
    w = torch.zeros(1, 1, 8, 1)
    w[:, :, 1, :] = w[:, :, 5, :] = 0.5  # positions 1.5/8 and 5.5/8
    _, center, spread = models.attend(w, torch.zeros(1, 1, 8, 1))
    assert np.allclose(center.numpy(), 3.5 / 8)
    assert np.allclose(spread.numpy(), 2 / 8)


def test_project_output_shape():
    assert models.Project(2, 3, 4)(torch.rand(2, 2, 8, 5)).shape == (2, 4, 5)
