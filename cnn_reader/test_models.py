"""Model plumbing: shapes, and decoding the ideal readings of a rendered plot back to its right answers."""
import numpy as np
import pandas as pd
import pytest
import torch

import common
import gen_data
import models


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
    """What a perfect StructNet would output, built from the targets (class ids in place of logits)."""
    t = [models.struct_targets(r) for r in d.itertuples()]
    get = lambda k: np.array([x[k] for x in t])  # noqa: E731
    logit = lambda k: 2 * get(k) - 1  # noqa: E731
    return {"x_digits": get("x_digits"), "x_fracs": get("x_fracs"), "is_K": logit("is_K"), "is_Wg": logit("is_Wg"),
            "exo_down": logit("exo_down"), "is_step": logit("is_step"), "visual_up": logit("visual_up"),
            "y_step": get("y_step"), "log_spacing": get("log_spacing"), "mass_digits": get("mass_digits"),
            "onset_frac": get("onset_frac"), "peak_frac": get("peak_frac"), "tg_frac": get("tg_frac"),
            "log_area": get("log_area") - models.LOG_AREA_CENTER}


def test_ideal_readings_decode_to_the_right_answers(labels):
    p = models.decode_struct(ideal_readings(labels))
    assert (p.type_id.to_numpy() == labels.type_id.to_numpy()).all()
    peak = labels.is_step == 0
    # float32 fractions at about 300 K: agreement to 1e-3 K is what they can hold; the pass mark is 2 K.
    assert np.allclose(p.peak_C[peak], labels.peak_C[peak], atol=1e-3)
    assert np.allclose(p.onset_C[peak], labels.onset_C[peak], atol=1e-3)
    assert np.allclose(p.tg_C[~peak], labels.tg_C[~peak], atol=1e-3)
    assert np.allclose(p.dH[peak], labels.dH[peak], rtol=1e-3)


def test_e2e_targets_decode_back(labels):
    t = [models.e2e_targets(r) for r in labels.itertuples()]
    get = lambda k: np.array([x[k] for x in t])  # noqa: E731
    p = models.decode_e2e({"type": np.eye(3)[get("type_id")], "onset": get("onset"), "peak": get("peak"),
                           "tg": get("tg"), "log_dH": get("log_dH")})
    peak = labels.is_step == 0
    assert np.allclose(p.peak_C[peak], labels.peak_C[peak]) and np.allclose(p.dH[peak], labels.dH[peak])
    assert np.allclose(p.tg_C[~peak], labels.tg_C[~peak]) and (p.type_id == labels.type_id).all()


@pytest.mark.parametrize("value,digits", [(0, [10, 10, 0]), (20, [10, 2, 0]), (100, [1, 0, 0]), (580, [5, 8, 0])])
def test_digits_round_trip(value, digits):
    assert models.digits_of(value) == digits
    assert models.value_of(np.array(digits)) == value


def test_digits_reject_out_of_range():
    with pytest.raises(ValueError):
        models.digits_of(-20)


def test_network_shapes_and_loss_are_finite(labels):
    net = models.StructNet()
    b = {"curve": torch.rand(2, 1, 256, 1024), "xstrip": torch.rand(2, 1, 88, 1024),
         "ystrip": torch.rand(2, 1, 512, 160), "title": torch.rand(2, 1, 56, 1024)}
    o = net(b)
    assert o["x_digits"].shape == (2, 2, 3, 11) and o["mass_digits"].shape == (2, 4, 10)
    assert ((o["peak_frac"] >= 0) & (o["peak_frac"] <= 1)).all()
    collate = torch.utils.data.default_collate
    t = collate([models.struct_targets(r) for r in labels.iloc[:2].itertuples()])
    t = {k: v.float() if v.is_floating_point() else v for k, v in t.items()}
    loss, _ = models.struct_loss(o, t)
    assert torch.isfinite(loss)
    e = models.E2ENet()(dict(image=torch.rand(2, 1, 400, 640)))
    assert e["type"].shape == (2, 3)
