"""Plots with several events on each curve: placement, the truth of each event, and the labels."""
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from PIL import Image

import common
import gen_events
import gen_multi
from gen_multi import generator


def settings(event, at, height, mid=150.0, width=6.0):
    """An event with exact settings, on a flat baseline at zero, with a Gaussian peak."""
    p = generator.draw_params("low", "flat", event, np.random.default_rng(1))
    return {**p, "event_C": at, "window_mid_C": mid, "height": height, "width_K": width,
            "skew": None if event == "glass_transition" else 0.0, "offset": 0.0, "slope": 0.0, "bow": 0.0, "noise_sd": 1e-3}


@pytest.fixture
def plots(monkeypatch, tmp_path):
    """Render plots with some factors fixed, and load their labels as a reader does."""
    monkeypatch.setattr(gen_events, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    real = gen_multi.plot_factors

    def load(seeds, **fixed):
        monkeypatch.setattr(gen_multi, "plot_factors", lambda s: {**real(s), **fixed})
        rows = [r for s in seeds for r in gen_events.make_one(("t", s))]
        assert all(set(r) == set(gen_events.COLUMNS) for r in rows)
        (tmp_path / "data/t").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(tmp_path / "data/t/labels.csv", index=False)
        return common.in_image(common.load_labels("t"))

    return load


def test_reach_follows_the_formulas_of_the_shapes():
    # Independent answers: a Gaussian falls to 2 % at 1.188 w, and the tanh step is 2 % from its levels at 0.973 w
    left, right = gen_events.reach(settings("melting", 150.0, 1.0, width=10.0))
    assert left == pytest.approx(11.88, abs=0.06) and right == pytest.approx(11.88, abs=0.06)
    left, right = gen_events.reach(settings("glass_transition", 150.0, 1.0, width=10.0))
    assert left == pytest.approx(9.73, abs=0.06) and right == pytest.approx(9.73, abs=0.06)
    left, right = gen_events.reach({**settings("melting", 150.0, 1.0, width=10.0), "skew": 1.0})
    assert right > left  # the tail is on the high temperature side


def test_events_of_a_curve_stay_apart_and_inside_the_window():
    for seed in range(60):
        for c in gen_events.make_curves(seed, 3):
            spans = [(p["event_C"] - gen_events.reach(p)[0], p["event_C"] + gen_events.reach(p)[1]) for p in c["params"]]
            assert spans[0][0] >= c["T"][0] + gen_events.MARGIN_K - 0.1
            assert spans[-1][1] <= c["T"][-1] - gen_events.MARGIN_K + 0.1
            assert all(a[1] <= b[0] + 1e-9 for a, b in zip(spans, spans[1:]))


def test_every_number_of_events_and_every_type_occurs():
    curves = [c for seed in range(60) for c in gen_events.make_curves(seed, 3)]
    assert {len(c["params"]) for c in curves} == {1, 2, 3}
    assert {p["event"] for c in curves for p in c["params"]} == set(generator.EVENTS)


def test_curves_of_a_plot_share_the_window():
    curves = gen_events.make_curves(5, 3)
    assert all((c["T"] == curves[0]["T"]).all() for c in curves)


def test_the_same_seed_gives_the_same_curves():
    for a, b in zip(gen_events.make_curves(7, 3), gen_events.make_curves(7, 3)):
        assert (a["noisy"] == b["noisy"]).all() and a["truth"] == b["truth"]


def test_a_step_moves_the_level_for_the_rest_of_the_curve_and_a_peak_keeps_its_answers():
    rng = np.random.default_rng(0)
    step, peak = settings("glass_transition", 130.0, 0.5), settings("melting", 170.0, 1.0)
    c = gen_events.build_curve([step, peak], rng)
    assert c["clean"][0] == pytest.approx(0, abs=1e-3)
    assert c["clean"][-1] == pytest.approx(-0.5, abs=1e-3)  # the step goes down by its height
    assert c["clean"][np.argmin(np.abs(c["T"] - 170))] == pytest.approx(-1.5, abs=1e-3)  # the peak goes on from there
    assert c["truth"][1] == gen_events.build_curve([peak], rng)["truth"][0]
    assert c["truth"][0]["tg_C"] == pytest.approx(130, abs=0.02)
    assert c["truth"][1]["peak_C"] == pytest.approx(170, abs=0.02)
    # Independent answer: the area of a Gaussian of height h and full width at half maximum w is 1.0645 h w
    area = np.sqrt(np.pi / np.log(2)) / 2 * 1.0 * 6.0
    assert c["truth"][1]["dH"] == pytest.approx(area / common.RATE, rel=1e-3)


def test_baseline_and_noise_are_those_of_the_highest_event():
    low = {**settings("melting", 130.0, 0.5), "offset": 9.0, "noise_sd": 1.0}
    high = {**settings("crystallization", 170.0, 1.0), "offset": 0.25, "noise_sd": 0.01}
    c = gen_events.build_curve([low, high], np.random.default_rng(0))
    assert c["clean"][0] == pytest.approx(0.25, abs=1e-3)
    assert (c["noisy"] - c["clean"]).std() == pytest.approx(0.01, rel=0.1)


def test_no_event_is_much_lower_than_the_highest_of_its_plot():
    for seed in range(60):
        heights = [p["height"] for c in gen_events.make_curves(seed, 3) for p in c["params"]]
        assert max(heights) / min(heights) <= gen_multi.MAX_HEIGHT_RATIO + 1e-9


def test_other_events_of_a_curve_hardly_change_what_is_measured_on_a_peak():
    """The same straight line and constructions on a peak's own stretch, with and without the other events on the curve."""
    def measured(x, y):
        return generator.peak_answers(x, y - (y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])))

    tops, onsets, areas = [], [], []
    for seed in range(60):
        for c in gen_events.make_curves(seed, 3):
            fine = np.linspace(c["T"][0], c["T"][-1], 10001)
            events = [generator.baseline_and_event(fine, p)[1] for p in c["params"]]
            for p, own in zip(c["params"], events):
                if len(events) > 1 and p["event"] != "glass_transition":
                    left, right = gen_events.reach(p)
                    m = (fine >= p["event_C"] - left) & (fine <= p["event_C"] + right)
                    a, b = measured(fine[m], sum(events)[m]), measured(fine[m], own[m])
                    tops.append(abs(a["peak_C"] - b["peak_C"]))
                    onsets.append(abs(a["onset_C"] - b["onset_C"]))
                    areas.append(100 * abs(a["enthalpy_J_per_g"] / b["enthalpy_J_per_g"] - 1))
    assert len(areas) > 100
    assert max(tops) < 0.5 and max(onsets) < 1  # K, against a pass mark of 2 K
    assert np.percentile(areas, 95) < 5  # %, against a pass mark of 10 %


def test_labels_have_one_row_per_event_with_the_rows_of_a_plot_together(plots):
    d = plots(range(7000, 7030))
    assert set(d.n_curves) == {1, 2, 3} and set(d.n_events) == {1, 2, 3}
    assert d.seed.is_monotonic_increasing
    assert (d.groupby("seed").curve.nunique() == d.groupby("seed").n_curves.first()).all()
    assert (d.groupby(["seed", "curve"]).size() == d.groupby(["seed", "curve"]).n_events.first()).all()
    tops = d.peak_C.fillna(d.tg_C)
    assert (tops.groupby([d.seed, d.curve]).diff().dropna() > 0).all()  # from left to right along each curve


def test_the_formulas_give_back_the_truth_from_the_labels(plots):
    d = plots(range(7100, 7130))
    v = common.values(d, d)
    peak, step = d.is_step == 0, d.is_step == 1
    assert (v.type_id == d.type_id).all()
    assert np.allclose(v.onset_C[peak], d.onset_C[peak]) and np.allclose(v.peak_C[peak], d.peak_C[peak])
    assert np.allclose(v.tg_C[step], d.tg_C[step]) and np.allclose(v.dH[peak], d.dH[peak])


def test_event_points_land_on_the_pixels_of_their_curve(plots, tmp_path):
    d = plots(range(7200, 7215), layout="stacked", colors="distinct", legend=False)
    checked = 0
    for r in d[d.color != "#000000"].itertuples():  # black is also the color of the text
        img = np.asarray(Image.open(tmp_path / "data" / r.path).convert("RGB"), dtype=int)
        ink = np.abs(img - np.array(to_rgb(r.color)) * 255).sum(axis=2) < 60
        x = (r.peak_frac if r.is_step == 0 else r.tg_frac) * r.W
        y = (1 - (r.ax_bottom + (r.event_y - r.ylim0) / (r.ylim1 - r.ylim0) * r.ax_h)) * r.H
        assert ink[int(y) - 6:int(y) + 7, int(x) - 6:int(x) + 7].any(), (r.seed, r.curve, r.event_number)
        checked += 1
    assert checked > 20
