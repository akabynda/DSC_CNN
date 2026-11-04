"""Plots with several curves: the generator's truth, the matching of slots to curves, and SetNet's plumbing."""
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.colors import to_rgb
from PIL import Image

import common
import gen_multi
import models
import train_multi


def plots_with(monkeypatch, tmp_path, **fixed):
    """Render one plot per seed with some of the plot's factors fixed, and load their labels as train_multi does."""
    monkeypatch.setattr(gen_multi, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    real = gen_multi.plot_factors
    monkeypatch.setattr(gen_multi, "plot_factors", lambda s: {**real(s), **fixed})

    def load(seeds):
        rows = [r for s in seeds for r in gen_multi.make_one(("t", s))]
        (tmp_path / "data/t").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(tmp_path / "data/t/labels.csv", index=False)
        return train_multi.load_plots("t")

    return load


def ideal_readings(d):
    """What a perfect SetNet would output (logits of +-1 for the yes/no heads), with the slots of each plot shuffled."""
    t = models.set_targets(d)
    k = common.MAX_CURVES
    o = {"exists": 2 * t["present"] - 1, "event_frac": t["event_frac"], "onset_frac": t["onset_frac"],
         "log_area": t["log_area"] - models.LOG_AREA_CENTER, "is_step": 2 * t["is_step"] - 1,
         "visual_up": 2 * t["visual_up"] - 1}
    rng = np.random.default_rng(0)
    order = np.stack([rng.permutation(k) for _ in t["present"]])
    o = {q: np.take_along_axis(v, order, axis=1) for q, v in o.items()}
    return {**o, "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}


def test_every_curve_shares_the_window_and_events_stay_in_it():
    for seed in range(40):
        kinds, curves = gen_multi.make_curves(seed, 3)
        assert all((c["T"] == curves[0]["T"]).all() for c in curves)
        for c in curves:
            t = c["truth"]
            event = t["peak_C"] if t["tg_mid_C"] is None else t["tg_mid_C"]
            mid = (c["T"][0] + c["T"][-1]) / 2
            assert abs(event - mid) <= gen_multi.EVENT_SPREAD_K + 0.5


def test_scaled_gaussian_keeps_the_area_of_its_formula():
    # Independent answer: the area of a Gaussian of height h and full width at half maximum w is 1.0645 h w
    f = dict(noise="low", baseline="flat", event="melting")
    for seed in range(200):
        c = gen_multi.make_curve_at(f, seed, 170.0, 165.0, scale=3.0)
        p = c["params"]
        if p["skew"] == 0:
            break
    assert p["skew"] == 0
    area = np.sqrt(np.pi / np.log(2)) / 2 * p["height"] * p["width_K"]
    assert c["truth"]["enthalpy_J_per_g"] == pytest.approx(area / common.RATE, rel=1e-3)
    plain = gen_multi.make_curve_at(f, seed, 170.0, 165.0)
    assert p["height"] == pytest.approx(3 * plain["params"]["height"])
    assert c["truth"]["peak_C"] == pytest.approx(plain["truth"]["peak_C"])
    assert c["truth"]["enthalpy_J_per_g"] == pytest.approx(3 * plain["truth"]["enthalpy_J_per_g"], rel=1e-6)


def test_no_event_is_much_lower_than_the_highest_of_its_plot():
    for seed in range(60):
        _, curves = gen_multi.make_curves(seed, 3)
        heights = [c["params"]["height"] for c in curves]
        assert max(heights) / min(heights) <= gen_multi.MAX_HEIGHT_RATIO + 1e-9


def test_stacked_curves_do_not_touch_and_shifted_curves_can():
    _, curves = gen_multi.make_curves(1, 3)
    gen_multi.place_vertically(curves, "stacked", np.random.default_rng(0))
    spans = sorted((c["noisy"].min(), c["noisy"].max()) for c in curves)
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
    _, curves = gen_multi.make_curves(1, 3)
    before = [c["noisy"].copy() for c in curves]
    gen_multi.place_vertically(curves, "overlaid", np.random.default_rng(0))
    assert all((c["noisy"] == b).all() for c, b in zip(curves, before))


def test_colors_of_each_mode():
    rng = np.random.default_rng(3)
    for _ in range(30):
        assert len(set(gen_multi.curve_colors("distinct", 3, rng))) == 3
        assert len(set(gen_multi.curve_colors("same", 3, rng))) == 1
        close = np.array([to_rgb(c) for c in gen_multi.curve_colors("close", 3, rng)])
        assert np.abs(close - close[0]).max() < 0.35


def test_ideal_answers_in_any_slot_order_give_the_right_values(monkeypatch, tmp_path):
    d = plots_with(monkeypatch, tmp_path, n_curves=3, layout="stacked")(range(7000, 7012))
    pred = models.decode_set(ideal_readings(d), d.loc[d.curve == 0, common.ORACLE_COLUMNS])
    assert train_multi.count_right(d, pred).all()
    m = common.metrics(d, models.align_answers(d, pred))
    assert m["type"] == 1 and m["onset_C_pass"] == 1 and m["peak_C_pass"] == 1 and m["dH_pass"] == 1
    assert m["onset_C_mae"] < 2e-3 and m["peak_C_mae"] < 2e-3 and m["tg_mae"] < 2e-3


def test_plots_of_different_sizes_line_up(monkeypatch, tmp_path):
    d = plots_with(monkeypatch, tmp_path)(range(7100, 7130))
    assert set(d.n_curves) == {1, 2, 3}
    t = models.set_targets(d)
    assert (t["present"].sum(axis=1) == d[d.curve == 0].n_curves.to_numpy()).all()
    second = d[d.curve == 1]
    event = second.peak_frac.fillna(second.tg_frac).to_numpy()
    assert np.allclose(t["event_frac"][second.plot_id.to_numpy(), 1], event)
    pred = models.decode_set(ideal_readings(d), d.loc[d.curve == 0, common.ORACLE_COLUMNS])
    assert train_multi.count_right(d, pred).all()
    assert common.metrics(d, models.align_answers(d, pred))["type"] == 1


def test_a_missing_answer_is_a_miss_and_an_extra_one_is_a_count_error(monkeypatch, tmp_path):
    d = plots_with(monkeypatch, tmp_path, n_curves=2, layout="stacked")(range(7200, 7203))
    o = ideal_readings(d)
    pred = models.decode_set(o, d.loc[d.curve == 0, common.ORACLE_COLUMNS])
    # Plot 0 loses one of its answers; plot 1 gets a third slot switched on, which stays unmatched
    lost = pred.index[(pred.plot_id == 0) & pred.exists][0]
    pred.loc[lost, "exists"] = False
    pred.loc[pred.index[(pred.plot_id == 1) & ~pred.exists][0], "exists"] = True
    assert train_multi.count_right(d, pred).tolist() == [False, False, True]
    aligned = models.align_answers(d, pred)
    assert aligned.type_id.isna().sum() == 1
    assert (aligned.type_id.to_numpy() == d.type_id.to_numpy()).sum() == len(d) - 1


def test_assign_slots_finds_the_cheapest_pairing():
    cost = np.array([[[9.0, 1.0, 5.0], [1.0, 9.0, 5.0], [5.0, 5.0, 0.0]]])
    slots, curves = models.assign_slots(cost, np.array([[1, 1, 1]]))[0].nonzero()
    assert slots.tolist() == [0, 1, 2] and curves.tolist() == [1, 0, 2]
    # Only two true curves: the third slot stays free, whatever its costs
    assert models.assign_slots(cost, np.array([[1, 1, 0]])).sum(axis=(0, 1)).tolist() == [1, 1, 0]


def targets_of(frac_event):
    n = len(frac_event)
    return {"present": torch.tensor([[1.0] * n]), "event_frac": torch.tensor([frac_event]),
            "onset_frac": torch.tensor([[f - 0.02 for f in frac_event]]), "log_area": torch.tensor([[-1.0] * n]),
            "is_step": torch.tensor([[0.0] * n]), "visual_up": torch.tensor([[1.0] * n]),
            "x_ticks": torch.tensor([[0.2, 0.8]]), "y_ticks": torch.tensor([[0.2, 0.8]])}


def outputs_of(t, order):
    logit = 20.0
    return {"event_frac": t["event_frac"][:, order], "onset_frac": t["onset_frac"][:, order],
            "log_area": (t["log_area"][:, order] - models.LOG_AREA_CENTER), "is_step": torch.full_like(t["is_step"], -logit),
            "visual_up": torch.full_like(t["is_step"], logit), "exists": torch.full_like(t["is_step"], logit),
            "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}


def test_set_loss_does_not_care_about_the_order_of_the_slots():
    t = targets_of([0.3, 0.5, 0.7])
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        loss, _ = models.set_loss(outputs_of(t, order), t)
        assert loss.item() == pytest.approx(0, abs=1e-5)


def test_set_loss_counts_the_error_of_the_matched_slot_only():
    t = targets_of([0.3, 0.5, 0.7])
    o = outputs_of(t, [2, 0, 1])
    o["event_frac"] = o["event_frac"].clone()
    o["event_frac"][0, 1] += 0.1 / 110  # 0.1 of a mark on one of three curves: 0.5 * 0.1**2 / 3
    _, terms = models.set_loss(o, t)
    assert terms["event"].item() == pytest.approx(0.5 * 0.01 / 3, rel=1e-2)


def test_empty_slots_learn_to_switch_off():
    t = targets_of([0.3, 0.5, 0.7])
    t["present"] = torch.tensor([[1.0, 1.0, 0.0]])
    o = outputs_of(t, [0, 1, 2])
    _, terms = models.set_loss(o, t)
    assert terms["exists"].item() == pytest.approx(20 / 3, rel=1e-3)  # one of three slots is on with logit 20
    o["exists"] = torch.tensor([[20.0, 20.0, -20.0]])
    assert models.set_loss(o, t)[1]["exists"].item() == pytest.approx(0, abs=1e-5)


def test_set_net_shapes_range_and_gradients():
    net = models.SetNet()
    o = net({"image": torch.rand(2, 3, 384, 640)})
    for q in ("event_frac", "onset_frac", "log_area", "is_step", "visual_up", "exists"):
        assert o[q].shape == (2, common.MAX_CURVES)
    assert o["x_ticks"].shape == (2, 2) and o["y_ticks"].shape == (2, 2)
    assert ((o["event_frac"] >= 0) & (o["event_frac"] <= 1)).all()
    t = targets_of([0.3, 0.5, 0.7])
    t = {q: torch.cat([v, v]) for q, v in t.items()}
    loss, _ = models.set_loss(o, t)
    loss.backward()
    assert net.slot_id.grad is not None and net.e1[0][0].weight.grad is not None


def test_load_rgb_keeps_the_color_of_a_line(tmp_path):
    a = np.full((10, 10, 3), 255, dtype=np.uint8)
    a[:, 5] = (255, 0, 0)
    Image.fromarray(a).save(tmp_path / "a.png")
    x = common.load_rgb(tmp_path / "a.png", 10, 10)
    assert x.shape == (3, 10, 10)
    assert x[:, 0, 0].tolist() == [0, 0, 0]  # white paper has no ink
    assert x[:, 0, 5].tolist() == [0, 1, 1]  # red is what is left when green and blue are taken away


def test_truth_lands_on_the_pixels_of_each_curve(monkeypatch, tmp_path):
    """Independent answer: on a plot with distinct colors, each curve's extreme, measured on its own pixels."""
    d = plots_with(monkeypatch, tmp_path, n_curves=3, layout="stacked", colors="distinct", legend=False,
                   style="plain", convention="exo_up", units="K_Wg")(range(7300, 7310))
    checked = 0
    for r in d[(d.is_step == 0) & (d.color != "#000000")].itertuples():  # black is also the color of the text
        img = np.asarray(Image.open(tmp_path / "data" / r.path).convert("RGB"), dtype=int)
        ink = np.abs(img - np.array(to_rgb(r.color)) * 255).sum(axis=2) < 60
        rows = np.flatnonzero(ink.any(axis=1))
        extreme = rows[0] if r.visual_up else rows[-1]
        col = np.flatnonzero(ink[extreme]).mean() + 0.5
        if r.noise == "low":  # noise moves the highest pixel away from the true top
            assert col == pytest.approx(r.peak_frac * r.W, abs=10)  # 10 px is about 1.2 K on this plot
            checked += 1
    assert checked >= 2
