"""RGB input, axes and the conversion to benchmark values."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from cnn_reader import common


def test_type_from_logic_truth_table():
    # exo up: a peak going up is exothermic. exo down: a peak going up is endothermic.
    is_step = np.array([0, 0, 0, 0, 1, 1])
    visual_up = np.array([1, 0, 1, 0, 0, 1])
    exo_down = np.array([0, 0, 1, 1, 0, 1])
    assert common.type_from_logic(is_step, visual_up, exo_down).tolist() == [1, 0, 0, 1, 2, 2]


def test_load_rgb_preserves_the_channels_of_a_benchmark_plot():
    path = common.ROOT / "dsc-read-bench/data/dev/dev_01.png"
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    ink = common.load_rgb(path, *rgb.shape[:2])
    np.testing.assert_allclose(ink, 1 - rgb.transpose(2, 0, 1) / 255)


@pytest.mark.parametrize("units,convention", [("C_mW", "exo_up"), ("K_Wg", "exo_down")])
def test_labels_on_a_gaussian(units, convention):
    # Area of a Gaussian with height 2 W/g and FWHM 6 K, heated at 10 K/min.
    area = 2 * 6 * np.sqrt(np.pi / (4 * np.log(2)))
    offset = 273.15 if units == "K_Wg" else 0
    d = pd.DataFrame([dict(units=units, convention=convention, event="melting", mass_mg=6.4,
                           xlim0=100 + offset, xlim1=210 + offset, x_step=20, y_offset_text="",
                           ylim0=-16, ylim1=4, y_step=5, peak_C=155, onset_C=150, tg_C=np.nan, dH=area * 6)])
    row = common.add_targets(common.add_oracle(d)).iloc[0]
    display_area = area * (6.4 if units == "C_mW" else 1)
    assert row.area_frac == pytest.approx(display_area / (110 * 20))
    assert row.peak_frac == pytest.approx(0.5)
    assert row.visual_up == (0 if convention == "exo_up" else 1)
    assert (row.x_a, row.x_b) == ((100, 200) if units == "C_mW" else (380, 480))
    assert (row.y_a, row.y_b) == (-15, 0)


def test_metrics_pass_marks_are_inclusive():
    truth = pd.DataFrame(dict(type_id=[0, 2], peak_C=[105.0, np.nan],
                              dH=[50.0, np.nan], tg_C=[np.nan, 120.0]))
    pred = pd.DataFrame(dict(type_id=[0, 0], peak_C=[107.5, 0.0],
                             dH=[55.0, 0.0], tg_C=[0.0, 118.0]))
    truth[common.BOUNDARY_COLUMNS] = [0.2, 0.4, 0.8, 0.6]
    pred[common.BOUNDARY_COLUMNS] = [0.2 + 1 / 160, 0.4, 0.8, 0.6 - 1 / 96]
    m = common.metrics(truth, pred)
    assert m["type"] == 0.5 and m["boundary_pass"] == 1 and m["peak_C_pass"] == 0
    assert m["dH_pass"] == 1 and m["tg_pass"] == 1


def test_boundary_check_requires_both_points_and_preserves_xy_pairs():
    pred = pd.DataFrame([
        [0.8, 0.6, 0.2, 0.4],  # reversed
        [0.8, 0.4, 0.2, 0.6],  # swapped x only
        [0.2, 0.4, 0.2, 0.4],  # duplicate
        [0.2, 0.4, 0.8, 0.6 + 1.01 / 96],
        [0.2 - 1.01 / 160, 0.4, 0.8, 0.6],
        [0.2, 0.4, np.nan, 0.6]], columns=common.BOUNDARY_COLUMNS)
    truth = pred.copy()
    truth[common.BOUNDARY_COLUMNS] = [0.2, 0.4, 0.8, 0.6]
    assert common.boundary_pass(truth, pred).tolist() == [True, False, False, False, False, False]


def dev_01_case(**changes):
    """The worked example on dev_01: the axes as drawn, °C and mW, 6.4 mg, ticks at 180 and 260 °C, -0.5 and 2.5 mW."""
    x0, xs, ys, y0 = 161.7, 110.0, 3.797, -1.0
    g = dict(a_x_frac=0.340, b_x_frac=0.540, peak_frac=0.4428, tg_frac=0.5, area_frac=0.1150, is_step=False, visual_up=False,
             f_a=(180 - x0) / xs, f_b=(260 - x0) / xs, g_a=(-0.5 - y0) / ys, g_b=(2.5 - y0) / ys)
    o = dict(x_a=180.0, x_b=260.0, y_a=-0.5, y_b=2.5, M=1.0, K0=0.0, m=6.4, rate=1 / 6, exo_down=0)
    for k, v in changes.items():
        (g if k in g else o)[k] = v
    return pd.DataFrame([g]), pd.DataFrame([o])


def test_values_on_dev_01():
    v = common.values(*dev_01_case()).iloc[0]
    assert (v.a_C, v.b_C) == pytest.approx((199.1, 221.1))
    assert v.peak_C == pytest.approx(210.408)
    assert v.dH == pytest.approx(45.03, abs=0.01)  # 45.04 in dev_01's truth; the inputs here are rounded
    assert v.type_id == 0  # goes down on an exo-up axis: melting


def test_values_on_a_kelvin_axis_without_mass():
    # Same picture with the axis written in K and W/g: temperatures come out the same, and ΔH has no mass in it
    g, o = dev_01_case(x_a=453.15, x_b=533.15, K0=273.15, m=1.0)
    v = common.values(g, o).iloc[0]
    assert (v.a_C, v.b_C) == pytest.approx((199.1, 221.1))
    assert v.dH == pytest.approx(0.1150 * 110 * 3.797 / (1 / 6))


def test_values_use_the_axis_multiplier():
    # Ticks written as -0.5 and 2.5 under a "1e-3" on the axis: the span is a thousand times smaller
    base = common.values(*dev_01_case()).iloc[0]
    v = common.values(*dev_01_case(M=1e-3)).iloc[0]
    assert v.dH == pytest.approx(base.dH * 1e-3)
    assert (v.a_C, v.b_C) == pytest.approx((base.a_C, base.b_C))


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
