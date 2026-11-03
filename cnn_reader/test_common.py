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
        curve, xstrip, ystrip = common.crops(ink)
        assert curve.shape == (256, 1024) and xstrip.shape == (88, 1024) and ystrip.shape == (512, 160)
        assert all(0 <= a.min() and a.max() <= 1 for a in (curve, xstrip, ystrip))


def test_metrics_pass_marks_are_inclusive():
    truth = pd.DataFrame(dict(type_id=[0, 2], onset_C=[100.0, np.nan], peak_C=[105.0, np.nan],
                              dH=[50.0, np.nan], tg_C=[np.nan, 120.0]))
    pred = pd.DataFrame(dict(type_id=[0, 0], onset_C=[102.0, 0.0], peak_C=[107.5, 0.0],
                             dH=[55.0, 0.0], tg_C=[0.0, 118.0]))
    m = common.metrics(truth, pred)
    assert m["type"] == 0.5 and m["onset_C_pass"] == 1 and m["peak_C_pass"] == 0
    assert m["dH_pass"] == 1 and m["tg_pass"] == 1


def dev_01_case(**changes):
    """The worked example on dev_01: the axes as drawn, °C and mW, 6.4 mg, ticks at 180 and 260 °C, -0.5 and 2.5 mW."""
    x0, xs, ys, y0 = 161.7, 110.0, 3.797, -1.0
    g = dict(onset_frac=0.340, peak_frac=0.4428, tg_frac=0.5, area_frac=0.1150, is_step=False, visual_up=False,
             f_a=(180 - x0) / xs, f_b=(260 - x0) / xs, g_a=(-0.5 - y0) / ys, g_b=(2.5 - y0) / ys)
    o = dict(x_a=180.0, x_b=260.0, y_a=-0.5, y_b=2.5, M=1.0, K0=0.0, m=6.4, rate=1 / 6, exo_down=0)
    for k, v in changes.items():
        (g if k in g else o)[k] = v
    return pd.DataFrame([g]), pd.DataFrame([o])


def test_values_on_dev_01():
    v = common.values(*dev_01_case()).iloc[0]
    assert v.onset_C == pytest.approx(199.1)
    assert v.peak_C == pytest.approx(210.408)
    assert v.dH == pytest.approx(45.03, abs=0.01)  # 45.04 in dev_01's truth; the inputs here are rounded
    assert v.type_id == 0  # goes down on an exo-up axis: melting


def test_values_on_a_kelvin_axis_without_mass():
    # Same picture with the axis written in K and W/g: temperatures come out the same, and ΔH has no mass in it
    g, o = dev_01_case(x_a=453.15, x_b=533.15, K0=273.15, m=1.0)
    v = common.values(g, o).iloc[0]
    assert v.onset_C == pytest.approx(199.1)
    assert v.dH == pytest.approx(0.1150 * 110 * 3.797 / (1 / 6))


def test_values_use_the_axis_multiplier():
    # Ticks written as -0.5 and 2.5 under a "1e-3" on the axis: the span is a thousand times smaller
    base = common.values(*dev_01_case()).iloc[0]
    v = common.values(*dev_01_case(M=1e-3)).iloc[0]
    assert v.dH == pytest.approx(base.dH * 1e-3)
    assert v.onset_C == pytest.approx(base.onset_C)


@pytest.mark.parametrize("is_step,goes_up,exo_down,expected", [
    (False, True, 0, 1), (False, False, 1, 1),  # with the exo direction: crystallization
    (False, False, 0, 0), (False, True, 1, 0),  # against it: melting
    (True, False, 0, 2), (True, True, 1, 2),    # a step: glass transition, whichever way it goes
])
def test_values_type_rule(is_step, goes_up, exo_down, expected):
    v = common.values(*dev_01_case(is_step=is_step, visual_up=goes_up, exo_down=exo_down)).iloc[0]
    assert v.type_id == expected


@pytest.mark.parametrize("changes", [dict(f_a=0.9, f_b=0.1), dict(g_a=0.5, g_b=0.5)])
def test_values_are_nan_when_ticks_are_found_out_of_order(changes):
    v = common.values(*dev_01_case(**changes)).iloc[0]
    assert np.isnan(v.dH)


def test_add_oracle_refuses_an_offset_text():
    d = pd.DataFrame(dict(y_offset_text=["1e-3"], xlim0=[0.0], xlim1=[110.0], x_step=[20.0], ylim0=[0.0], ylim1=[1.0],
                          y_step=[0.2], units=["C_mW"], mass_mg=[5.0], convention=["exo_up"]))
    with pytest.raises(ValueError):
        common.add_oracle(d)
