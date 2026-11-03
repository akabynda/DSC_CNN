"""The stress renderer must match the benchmark's renderer when nothing is shifted, and keep the truth right when it is."""
import numpy as np
import pytest
from PIL import Image

import common
import stress
from generator import make_curve
import render


@pytest.mark.parametrize("style", render.STYLES)
def test_no_options_gives_the_same_pixels_as_render_draw(tmp_path, style):
    c = make_curve("medium", "curved", "melting", 42)
    T, y, tl, yl = render.convert(c, "exo_down", "C_mW", 7.5)
    render.draw(T, y, tl, yl, "exo_down", style, "t", tmp_path / "a.png")
    stress.draw_variant(T, y, tl, yl, "exo_down", style, "t", tmp_path / "b.png")
    a, b = (np.asarray(Image.open(tmp_path / n).convert("RGB")) for n in ("a.png", "b.png"))
    assert (a == b).all()


def test_shifted_window_keeps_the_event_truth():
    f = dict(noise="low", baseline="flat", event="melting")
    base = stress.make_curve_shifted(f, 77, {})
    wide = stress.make_curve_shifted(f, 77, {"window": 200})
    assert base["T"][-1] - base["T"][0] == pytest.approx(100)
    assert wide["T"][-1] - wide["T"][0] == pytest.approx(200)
    assert wide["truth"]["peak_C"] == pytest.approx(base["truth"]["peak_C"], abs=0.02)
    assert wide["truth"]["enthalpy_J_per_g"] == pytest.approx(base["truth"]["enthalpy_J_per_g"], rel=0.01)


def test_lorentzian_area_matches_the_formula():
    # Area of height h, FWHM w over +-L: h w arctan(2 L / w), checked on a peak well inside its window
    f = dict(noise="low", baseline="flat", event="crystallization")
    c = stress.make_curve_shifted(f, 12, {"shape": stress.lorentzian})
    p = c["params"]
    lo, hi = c["T"][0], c["T"][-1]
    area = p["height"] * p["width_K"] / 2 * (np.arctan(2 * (hi - p["event_C"]) / p["width_K"])
                                             + np.arctan(2 * (p["event_C"] - lo) / p["width_K"]))
    assert c["truth"]["enthalpy_J_per_g"] == pytest.approx(area / common.RATE, rel=1e-3)


def test_doubled_noise_has_twice_the_spread():
    f = dict(noise="high", baseline="flat", event="glass_transition")
    c = stress.make_curve_shifted(f, 5, {"noise": 2.0})
    measured = np.std(c["noisy"] - c["clean"])
    assert measured == pytest.approx(2 * c["params"]["noise_sd"], rel=0.1)  # 1001 points: about 2 % sampling error
