"""Unit tests. No network and no generated data: every plot is rendered into pytest's temporary folder."""
import numpy as np
import pandas as pd
import pytest

import common
import gen_data
from generator import make_curve


def test_type_from_logic_truth_table():
    # exo up: a peak going up is exothermic. exo down: a peak going up is endothermic.
    is_step = np.array([0, 0, 0, 0, 1, 1])
    visual_up = np.array([1, 0, 1, 0, 0, 1])
    exo_down = np.array([0, 0, 1, 1, 0, 1])
    assert common.type_from_logic(is_step, visual_up, exo_down).tolist() == [1, 0, 0, 1, 2, 2]


def test_find_axes_ignores_a_long_flat_curve():
    ink = np.zeros((100, 200), dtype=np.float32)
    ink[10, 20:190] = ink[80, 20:190] = 1
    ink[10:81, 20] = ink[10:81, 189] = 1
    ink[50, 22:188] = 1  # a flat curve as dark and as long as the spines
    assert common.find_axes(ink) == (20, 189, 10, 80)


def test_find_axes_raises_without_a_box():
    with pytest.raises(ValueError):
        common.find_axes(np.zeros((50, 50), dtype=np.float32))


def test_pad_to_keeps_right_edge_and_top():
    a = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    out = common.pad_to(a, 3, 2)
    assert out.tolist() == [[2, 3], [5, 6], [0, 0]]
    out = common.pad_to(a, 2, 4)
    assert out.tolist() == [[0, 1, 2, 3], [0, 4, 5, 6]]


@pytest.mark.parametrize("units,convention", [("C_mW", "exo_up"), ("K_Wg", "exo_down")])
def test_labels_on_a_rendered_gaussian(tmp_path, monkeypatch, units, convention):
    """Known answer: a Gaussian's area is height x FWHM x sqrt(pi / (4 ln 2)), independent of the generator's own
    numerical integration. The labels must turn it into the right fractions of the axes box."""
    seed = next(s for s in range(100, 400) if make_curve("low", "flat", "melting", s)["params"]["skew"] == 0.0)
    monkeypatch.setattr(gen_data, "ROOT", tmp_path)
    monkeypatch.setattr(gen_data, "factors", lambda s: dict(
        noise="low", baseline="flat", event="melting", convention=convention, units=units, style="plain"))
    row = gen_data.make_one(("t", seed))
    p = make_curve("low", "flat", "melting", seed)["params"]
    area_W_per_g_K = p["height"] * p["width_K"] * np.sqrt(np.pi / (4 * np.log(2)))

    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    (tmp_path / "data/t").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(tmp_path / "data/t/labels.csv", index=False)
    d = common.load_labels("t").iloc[0]

    assert d.dH == pytest.approx(area_W_per_g_K / common.RATE, rel=1e-3)
    display_area = area_W_per_g_K * (d.mass_mg if units == "C_mW" else 1)
    assert d.area_frac == pytest.approx(display_area / (d.xspan * d.yspan), rel=1e-3)
    assert d.xspan == pytest.approx(110)  # 100 K of data plus Matplotlib's 5 % margin on each side
    shown_peak = d.peak_C + (273.15 if units == "K_Wg" else 0)
    assert d.xlim0 + d.peak_frac * d.xspan == pytest.approx(shown_peak)
    assert d.visual_up == (0 if convention == "exo_up" else 1)  # melting goes down on an exo-up plot


def test_crops_shapes_and_axes_box(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_data, "ROOT", tmp_path)
    for style in ("plain", "printout", "report"):
        monkeypatch.setattr(gen_data, "factors", lambda s, st=style: dict(
            noise="high", baseline="curved", event="crystallization", convention="exo_down", units="K_Wg", style=st))
        row = gen_data.make_one(("t", 123))
        ink = common.load_ink(tmp_path / "data" / row["path"])
        left, right, top, bottom = common.find_axes(ink)
        assert abs(left - row["ax_left"] * row["W"]) <= 2
        assert abs(right - (row["ax_left"] + row["ax_w"]) * row["W"]) <= 2
        assert abs(top - (1 - row["ax_bottom"] - row["ax_h"]) * row["H"]) <= 2
        assert abs(bottom - (1 - row["ax_bottom"]) * row["H"]) <= 2
        curve, xstrip, ystrip, title = common.crops(ink)
        assert curve.shape == (256, 1024) and xstrip.shape == (88, 1024)
        assert ystrip.shape == (512, 160) and title.shape == (56, 1024)
        assert all(0 <= a.min() and a.max() <= 1 for a in (curve, xstrip, ystrip, title))


def test_metrics_pass_marks_are_inclusive():
    truth = pd.DataFrame(dict(type_id=[0, 2], onset_C=[100.0, np.nan], peak_C=[105.0, np.nan],
                              dH=[50.0, np.nan], tg_C=[np.nan, 120.0]))
    pred = pd.DataFrame(dict(type_id=[0, 0], onset_C=[102.0, 0.0], peak_C=[107.5, 0.0],
                             dH=[55.0, 0.0], tg_C=[0.0, 118.0]))
    m = common.metrics(truth, pred)
    assert m["type"] == 0.5 and m["onset_C_pass"] == 1 and m["peak_C_pass"] == 0
    assert m["dH_pass"] == 1 and m["tg_pass"] == 1
