"""PointNet targets, decoding and scores on hand-written event labels."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cnn_reader import common
from cnn_reader import models
from cnn_reader import train_events
from cnn_reader.models import TAG_SIZE


@pytest.fixture
def label_rows(monkeypatch, tmp_path):
    """Three plots in file order with a gap in the seeds, multiple curves and repeated events."""
    rows = [
        # seed, curve, event, onset, peak, enthalpy, Tg, point height
        (1000, 0, "melting", 16, 20, 40, None, -3),
        (1000, 0, "glass_transition", None, None, None, 45, -2),
        (1000, 0, "crystallization", 71, 76, 80, None, -1),
        (1000, 1, "melting", 15, 20, 12, None, 1),
        (1000, 2, "crystallization", 56, 61, 35, None, 4),
        (1002, 0, "glass_transition", None, None, None, 53, 0),
        (1003, 0, "crystallization", 41, 46, 22, None, 2),
        (1003, 1, "melting", 31, 35, 18, None, -3),
    ]
    d = pd.DataFrame(rows, columns=["seed", "curve", "event", "onset_C", "peak_C", "dH", "tg_C", "event_y"])
    d["path"] = "1/" + d.seed.astype(str) + ".png"
    d["n_curves"] = d.groupby("seed").curve.transform("nunique")
    d["n_events"] = d.groupby(["seed", "curve"]).event.transform("size")
    d = d.assign(units="C_mW", x_unit="°C", y_unit="mW", panel=0, axis="main",
                 direction="heating", rate_K_per_min=10, convention="exo_up", mass_mg=6, xlim0=0, xlim1=100, ylim0=-5,
                 ylim1=5, ax_left=0.1, ax_bottom=0.1, ax_w=0.8, ax_h=0.8, x_step=20, y_step=2,
                 y_offset_text="")
    d["img_W"], d["img_H"] = 1000, 500
    d["peak_x"], d["tg_x"] = 100 + 8 * d.peak_C, 100 + 8 * d.tg_C
    y = 250 - 40 * d.event_y
    d["peak_y"], d["tg_y"] = y.where(d.peak_C.notna()), y.where(d.tg_C.notna())
    d["start_C"] = d.onset_C.fillna(d.tg_C - 3)
    d["end_C"] = d.peak_C.fillna(d.tg_C) + 4
    d["start_x"], d["end_x"] = 100 + 8 * d.start_C, 100 + 8 * d.end_C
    d["start_y"], d["end_y"] = y - 10, y + 15
    monkeypatch.setattr(common, "DATA", tmp_path)

    def read_labels(path):
        assert path == tmp_path / "example" / "labels.csv"
        return d.copy()

    monkeypatch.setattr(pd, "read_csv", read_labels)
    return d


@pytest.fixture
def labels(label_rows):
    return train_events.load_events("example")


def test_different_masses_on_one_plot_require_mass_normalized_units(label_rows):
    label_rows.loc[label_rows.seed == 1003, "mass_mg"] = 9
    assert train_events.load_events("example").m.iloc[-1] == 9
    label_rows.loc[label_rows.curve == 1, "mass_mg"] = 12
    with pytest.raises(ValueError, match="mass"):
        train_events.load_events("example")
    label_rows["units"], label_rows["x_unit"], label_rows["y_unit"] = "K_Wg", "K", "W/g"
    assert train_events.load_events("example").m.eq(1).all()


@pytest.mark.parametrize("column,value", [("x_unit", "K"), ("y_unit", "W/g"), ("rate_K_per_min", 5),
                                          ("direction", "cooling"), ("panel", 1), ("axis", "right")])
def test_incompatible_axes_or_scan_are_rejected(label_rows, column, value):
    label_rows.loc[0, column] = value
    with pytest.raises(ValueError, match="PointNet"):
        train_events.load_events("example")


def test_split_paths_and_plot_indices_skip_failed_seeds(labels, tmp_path):
    plots = train_events.EventSets(labels)
    assert len(plots) == 3
    assert plots.t["present"].sum(axis=1).tolist() == [5, 1, 2]
    assert Path(plots.paths[0]) == tmp_path / "example/1/1000.png"
    assert plots.t["event_frac"][0, 0] == pytest.approx(0.26)
    assert plots.t["point_y"][0, 0] == pytest.approx(0.26)
    assert plots.t["boundaries"].shape == (3, 5, 2, 2)
    np.testing.assert_allclose(plots.t["boundaries"][0, 0], [[0.228, 0.28], [0.292, 0.23]])
    np.testing.assert_allclose(plots.t["boundaries"][0, 1], [[0.436, 0.36], [0.492, 0.31]])
    assert not plots.t["boundaries"][1, 1:].any()
    assert train_events.load_events("example", 0, 2).seed.unique().tolist() == [1000, 1002]
    rest = train_events.load_events("example", 2)
    assert rest.seed.tolist() == [1003, 1003] and rest.plot_id.tolist() == [0, 0]


def test_final_pixel_positions_include_zero_and_override_axes_geometry(label_rows):
    label_rows.loc[0, ["peak_x", "peak_y", "start_x", "end_y"]] = [333, 119, 0, 0]
    r = train_events.load_events("example").iloc[0]
    assert (r.peak_frac, r.point_y, r.a_x_frac, r.b_y_frac_bottom) == pytest.approx((0.333, 0.762, 0, 1))


def test_exported_area_overrides_enthalpy_in_single_scale_loader(label_rows):
    label_rows["area_frac"] = np.where(label_rows.peak_C.notna(), 0.0128, np.nan)
    label_rows["area_axes_frac"] = label_rows.area_frac / 0.64
    label_rows["area_px2"] = label_rows.area_frac * 1000 * 500
    label_rows.loc[0, "dH"] = 9999
    data = train_events.load_events("example")
    np.testing.assert_allclose(data.area_frac, label_rows.area_frac)
    assert models.event_targets(data)["log_area"][0, 0] == pytest.approx(np.log10(0.0128))


@pytest.mark.parametrize("column", ["area_frac", "area_axes_frac", "area_px2"])
def test_partial_generator_area_format_is_rejected(label_rows, column):
    label_rows[column] = 0.2
    with pytest.raises(ValueError, match="Incomplete dscgen peak area"):
        train_events.load_events("example")


@pytest.mark.parametrize("field,bad", [("end_x", np.nan), ("start_y", np.inf), ("tg_x", np.nan), ("img_W", 0)])
def test_incomplete_coordinates_raise_instead_of_silently_training_on_zero(label_rows, field, bad):
    label_rows[field] = label_rows[field].astype(float)
    label_rows.loc[1, field] = bad
    with pytest.raises(ValueError, match="two complete boundary points|image size"):
        train_events.load_events("example")


def test_target_padding_follows_the_largest_plot(labels):
    one = labels[labels.plot_id == 0]
    d = pd.concat([labels, one, one], ignore_index=True).sort_values("plot_id", kind="stable")
    # Give all 15 points distinct cells.
    positions = np.linspace(0.1, 0.9, 15)
    for column in ("peak_frac", "tg_frac"):
        present = d.loc[d.plot_id == 0, column].notna().to_numpy()
        d.loc[d.plot_id == 0, column] = np.where(present, positions, np.nan)
    t = models.event_targets(d)
    assert t["present"].shape == (3, 15)
    assert t["present"].sum(axis=1).tolist() == [15, 1, 2]
    assert t["curve"][0].tolist() == one.curve.tolist() * 3
    assert models.event_targets(one)["present"].shape == (1, 5)
    assert np.bincount(map_readings(d)["plot"]).tolist() == [15, 1, 2]


@pytest.mark.parametrize("scale", [1, 2])
def test_adjacent_scores_return_one_point_per_eligible_cell(scale):
    field = torch.zeros(2, 10 + TAG_SIZE, 96 * scale, 160 * scale)
    field[:, 0] = -20
    field[0, 0, :2, :2] = torch.tensor([[4., 3.], [2., 1.]])
    field[1, 0, 0, 0] = 0
    points = models.find_points({"map": field}, min_score=.5)
    assert points["plot"].tolist() == [0] * 4
    torch.testing.assert_close(points["score"], torch.tensor([4., 3., 2., 1.]).sigmoid())


def test_heat_map_matches_dense_maximum_with_many_events_and_masked_slots():
    rng = torch.Generator().manual_seed(7)
    row = torch.randint(0, 17, (3, 513), generator=rng)
    col = torch.randint(0, 36, row.shape, generator=rng)
    present = torch.rand(row.shape, generator=rng).round()
    present[0].zero_()
    y = torch.arange(17).view(1, 1, 17, 1)
    x = torch.arange(36).view(1, 1, 1, 36)
    dist = (y - row[:, :, None, None]) ** 2 + (x - col[:, :, None, None]) ** 2
    full = torch.exp(-dist / (2 * models.POINT_SIGMA ** 2))
    expected = (full * present[:, :, None, None]).amax(dim=1)
    assert torch.equal(models.point_heat(row, col, present, 17, 36), expected)


def tags_of(curve):
    return 2 * np.eye(TAG_SIZE, dtype=np.float32)[curve]  # squared distance 8 between curves


def ideal_map(t, h=96, w=160):
    """The map a perfect PointNet would output for targets t (tensors)."""
    plots = t["present"].shape[0]
    m = torch.zeros(plots, 10 + TAG_SIZE, h, w)
    m[:, 0] = -20.0
    row, col = models.point_cells(t, h, w)
    for b, e in zip(*torch.nonzero(t["present"] > 0, as_tuple=True)):
        r, c = row[b, e], col[b, e]
        v = m[b, :, r, c]
        v[0] = 20.0
        v[1] = t["event_frac"][b, e] * w - c - 0.5
        v[2] = (1 - t["point_y"][b, e]) * h - r - 0.5
        origin = torch.stack([(c + 0.5) / w, 1 - (r + 0.5) / h])
        v[3:7] = ((t["boundaries"][b, e] - origin) / 0.1).flatten()
        v[7] = t["log_area"][b, e] - models.LOG_AREA_CENTER
        v[8] = 40 * t["is_step"][b, e] - 20
        v[9] = 40 * t["visual_up"][b, e] - 20
        v[10:] = torch.as_tensor(tags_of(t["curve"][b, e].numpy()))
    return m


def map_readings(d):
    t = {q: torch.as_tensor(v) for q, v in models.event_targets(d).items()}
    o = {"map": ideal_map(t), "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}
    r = models.to_numpy_readings({**models.find_points(o), "x_ticks": o["x_ticks"], "y_ticks": o["y_ticks"]})
    r["plot"] = r["plot"].astype(np.int64)
    return r


def results(d, r):
    pred, _ = train_events.answers_of(r, d, threshold=0.5)
    aligned = models.align_answers(d, pred)
    return aligned, train_events.plot_results(d, pred, aligned)


def test_ideal_outputs_give_the_right_values_and_curves(labels):
    d = labels
    assert d.n_events.max() == 3 and d.n_curves.max() == 3
    aligned, p = results(d, map_readings(d))
    assert p.all_right.all()
    assert p.curves_right.all() and (p.pairs == p.pairs_right).all()
    m = common.metrics(d, aligned)
    assert m["type"] == 1 and m["dH_pass"] == 1 and m["boundary_pass"] == 1
    assert m["peak_C_mae"] < 2e-3 and m["tg_mae"] < 2e-3
    np.testing.assert_allclose(aligned[["a_C", "b_C"]], d[["start_C", "end_C"]], atol=2e-3)


def test_swapping_selected_pairs_keeps_assignment_and_scores(labels):
    r = map_readings(labels)
    pred, _ = train_events.answers_of(r, labels, threshold=0.5)
    r["boundaries"][::2] = r["boundaries"][::2, ::-1].copy()
    swapped, _ = train_events.answers_of(r, labels, threshold=0.5)
    truth = labels[labels.plot_id == 0]
    np.testing.assert_allclose(models.answer_costs(truth, pred), models.answer_costs(truth, swapped))
    assert train_events.scores(labels, pred) == train_events.scores(labels, swapped)
    assert train_events.score_of(train_events.scores(labels, swapped)) == 1.0
    assert results(labels, r)[1].all_right.all()


@pytest.mark.parametrize("axis", ["x_ticks", "y_ticks"])
def test_invalid_ticks_fail_physical_values_but_keep_boundary_matching(labels, axis):
    r = map_readings(labels)
    r[axis] = r[axis][:, ::-1]
    pred, _ = train_events.answers_of(r, labels, threshold=0.5)
    for frame in (pred, pred.iloc[::-1].reset_index(drop=True)):
        scores = train_events.scores(labels, frame)
        assert scores["boundary_pass"] == 1 and scores["grouped"] == 1 and scores["type"] == 1
        # The second plot contains only Tg, which needs no enthalpy or vertical scale.
        assert scores["dH_pass"] == 0
        assert scores["all_right"] == (1 / 3 if axis == "y_ticks" else 0)
        assert scores["tg_pass"] == scores["peak_C_pass"] == int(axis == "y_ticks")


@pytest.mark.parametrize("is_step", [0, 1])
def test_epoch_selection_requires_examples_for_both_physical_checks(labels, is_step):
    train_events.check_selection(labels)
    with pytest.raises(ValueError, match="peaks and glass transitions"):
        train_events.check_selection(labels[labels.is_step == is_step])


def test_invalid_vertical_scale_does_not_favor_an_extra_step_over_a_matching_peak(labels):
    d = labels[labels.plot_id == 2].reset_index(drop=True).assign(plot_id=0)
    r = map_readings(d)
    r["y_ticks"] = r["y_ticks"][:, ::-1]
    pred, _ = train_events.answers_of(r, d, threshold=0.5)
    extra = pred.iloc[:1].assign(is_step=True, type_id=2, a_x_frac=0.99)
    scores = train_events.scores(d, pd.concat([pred, extra], ignore_index=True))
    assert scores["boundary_pass"] == scores["type"] == 1
    assert scores["dH_pass"] == scores["count"] == 0


def test_one_shifted_boundary_on_a_step_fails_the_pair_and_the_plot(labels):
    r = map_readings(labels)
    r["boundaries"][r["plot"] == 1, 1, 1] += 1.1 / 96
    aligned, plots = results(labels, r)
    assert plots.all_right.tolist() == [True, False, True]
    assert common.metrics(labels, aligned)["boundary_pass"] == pytest.approx(7 / 8)
    row = train_events.group_row("all", "", labels, aligned, plots)
    assert row["boundary"] == "7/8"


def test_a_wrong_curve_fails_the_grouping_and_not_the_values(labels):
    r = map_readings(labels)
    # Isolate one of the three events of curve 0 on plot 0.
    i = np.flatnonzero((r["plot"] == 0) & (r["tag"][:, 0] > 0))[0]
    r["tag"][i] = tags_of(7)
    _, p = results(labels, r)
    assert not p.grouped[0] and not p.all_right[0] and p.pairs_right[0] < p.pairs[0]
    assert p.values_right[0] and p.count_right[0]
    assert p.drop(0).all_right.all()


def test_a_missing_answer_and_an_extra_one_fail_the_count(labels):
    r = map_readings(labels)
    # Move one detection from plot 0 to plot 1.
    r["plot"][0] = 1
    aligned, p = results(labels, r)
    assert p.count_right.tolist() == [False, False, True]
    assert not p.all_right[0] and not p.all_right[1] and p.all_right[2]
    assert aligned.type_id[labels.plot_id == 0].isna().sum() == 1


def test_no_points_above_threshold_counts_every_event_as_missed(labels):
    r = map_readings(labels)
    r["score"][:] = 0.1
    aligned, p = results(labels, r)
    assert aligned.type_id.isna().all()
    assert common.metrics(labels, aligned)["boundary_pass"] == 0
    assert (p.found == 0).all() and (p.groups == 0).all()
    assert not p.all_right.any()


def test_wilson_known_value():
    lo, hi = train_events.wilson(72, 72)
    assert lo == pytest.approx(72 / (72 + 1.959964**2))
    assert hi == pytest.approx(1.0)
    assert train_events.wilson(0, 0) == (0.0, 1.0)


def test_gaps_to_events_on_the_same_and_other_curves():
    d = pd.DataFrame({"plot_id": [0, 0, 0, 1], "curve": [0, 0, 1, 0], "peak_C": [100.0, np.nan, 111.0, 50.0],
                      "tg_C": [np.nan, 130.0, np.nan, np.nan]})
    assert train_events.gaps(d, True).tolist() == [30.0, 30.0, np.inf, np.inf]
    assert train_events.gaps(d, False).tolist() == [11.0, 19.0, 11.0, np.inf]


def test_best_threshold_counts_the_points():
    plot = np.array([0, 0, 1])
    score = np.array([0.9, 0.2, 0.8])
    assert train_events.best_threshold(plot, score, np.array([1, 1])) == pytest.approx(0.25)
    assert train_events.best_threshold(plot, score, np.array([2, 1])) == pytest.approx(0.05)


def tiny_targets():
    """One plot: curve 0 with two events, curve 1 with one."""
    k = 4  # three events and one padding entry

    def row(*v):
        return torch.tensor([list(v) + [0.0] * (k - len(v))])
    pair = torch.tensor([[[[0.28, 0.58], [0.32, 0.64]], [[0.58, 0.2], [0.64, 0.4]],
                          [[0.48, 0.36], [0.54, 0.32]], [[0., 0.], [0., 0.]]]])
    return {"present": row(1.0, 1.0, 1.0), "event_frac": row(0.3, 0.6, 0.5), "boundaries": pair,
            "log_area": row(-1.0, -1.5, -1.2), "is_step": row(0.0, 1.0, 0.0), "visual_up": row(1.0, 0.0, 1.0),
            "curve": torch.tensor([[0, 0, 1] + [0] * (k - 3)]), "point_y": row(0.7, 0.3, 0.5),
            "x_ticks": torch.tensor([[0.2, 0.8]]), "y_ticks": torch.tensor([[0.2, 0.8]])}


def test_tags_do_not_depend_on_the_names_of_the_curves():
    tag = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [9.0, 9.0]]])
    on = torch.tensor([[True, True, True, False]])
    a = models.tag_loss(tag, torch.tensor([[0, 0, 1, 0]]), on)
    b = models.tag_loss(tag, torch.tensor([[2, 2, 0, 0]]), on)
    assert a.item() == pytest.approx(b.item()) and a.item() < 0.01
    assert models.tag_loss(tag, torch.tensor([[0, 1, 1, 0]]), on).item() > 3


def test_group_by_tags_within_each_plot():
    plot = np.array([0, 0, 0, 1, 1, 2])
    tags = np.array([[0.0, 0], [0.1, 0], [3, 3], [0, 0], [5, 5], [1, 1]])
    g = models.group_by_tags(plot, tags)
    assert g[0] == g[1] and g[2] != g[0]
    assert g[3] != g[4] and g[5] == 0


def test_point_heat_is_one_at_the_cell_of_a_point_and_falls_off():
    t = tiny_targets()
    row, col = models.point_cells(t, 96, 160)
    heat = models.point_heat(row, col, t["present"], 96, 160)
    r, c = row[0, 0], col[0, 0]
    assert heat[0, r, c] == 1 and heat[0, r, c + 1] == pytest.approx(np.exp(-0.5))
    assert (heat[0] > 0.999).sum() == 3  # the three events, and nothing for the padding at the corner
    assert heat[0, 95, 0] < 1e-6


def test_focal_loss_prefers_the_right_map():
    target = torch.zeros(1, 10, 10)
    target[0, 5, 5] = 1
    right = torch.full((1, 10, 10), -9.0)
    right[0, 5, 5] = 9.0
    assert models.focal_loss(right, target).item() < 1e-3
    assert models.focal_loss(torch.zeros(1, 10, 10), target).item() > 1


def test_point_loss_is_zero_on_the_ideal_map_and_counts_a_shift_in_kelvin():
    t = tiny_targets()
    o = {"map": ideal_map(t), "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}
    loss, terms = models.point_loss(o, t)
    assert loss.item() < 0.02
    o["map"] = o["map"].clone()
    row, col = models.point_cells(t, 96, 160)
    o["map"][0, 1, row, col] += 160 / 110  # 1 K to the right, for all three events: 0.5 by the Huber loss
    assert models.point_loss(o, t)[1]["event"].item() == pytest.approx(0.5, rel=1e-2)


def test_boundary_loss_chooses_per_event_and_counts_a_step_as_one_task():
    t = tiny_targets()
    o = {"map": ideal_map(t), "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}
    original, terms = models.point_loss(o, t)
    assert terms["boundary"].item() < 1e-9
    t["boundaries"][0, 1] = t["boundaries"][0, 1].flip(0)
    t["boundaries"][0, 3] = 100  # padding
    assert models.point_loss(o, t)[0].item() == pytest.approx(original.item())
    # One step, one x and one y off by a scaled unit each, out of 3 events × 4 coordinates.
    t["boundaries"][0, 1, 0] += torch.tensor([1 / 110, 1 / 100])
    total, terms = models.point_loss(o, t)
    assert terms["boundary"].item() == pytest.approx(1 / 12, abs=1e-6)
    assert total.item() - original.item() == pytest.approx(1 / 12, abs=1e-6)


def test_pair_loss_and_gradients_preserve_xy_and_ignore_permutation():
    t = tiny_targets()
    target, present = t["boundaries"], t["present"]
    pred = (target + 0.003).requires_grad_()
    loss = models.boundary_loss(pred, target, present)
    swapped = models.boundary_loss(pred, target.flip(-2), present)
    torch.testing.assert_close(loss, swapped)
    grad = torch.autograd.grad(loss, pred)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(swapped, pred)[0])
    assert not grad[0, 3].any()
    assert models.boundary_loss(target.flip(-2), target, present) == 0
    assert models.boundary_loss(target[..., :1, :].expand_as(target), target, present) > 0
    mixed = target.clone()
    mixed[..., 0] = target[..., 0].flip(-1)
    assert models.boundary_loss(mixed, target, present) > 0


def test_find_points_reads_what_the_map_says():
    t = tiny_targets()
    p = models.find_points({"map": ideal_map(t)})
    assert sorted(p["event_frac"].tolist()) == pytest.approx([0.3, 0.5, 0.6], abs=1e-5)
    assert sorted(p["point_y"].tolist()) == pytest.approx([0.3, 0.5, 0.7], abs=1e-5)
    assert (p["score"] > 0.999).all()
    assert p["boundaries"].shape == (3, 2, 2)
    assert len(models.find_points({"map": torch.full((1, 10 + TAG_SIZE, 96, 160), -20.0)})["plot"]) == 0


def test_point_net_shapes_range_and_gradients():
    torch.manual_seed(0)
    net = models.PointNet()
    o = net({"image": torch.rand(2, 3, 384, 640)})
    assert o["map"].shape == (2, 10 + TAG_SIZE, 96, 160)
    assert o["x_ticks"].shape == (2, 2) and o["y_ticks"].shape == (2, 2)
    assert torch.sigmoid(o["map"][:, 0]).mean() < 0.5
    t = {q: torch.cat([v, v]) for q, v in tiny_targets().items()}
    models.point_loss(o, t)[0].backward()
    assert net.e1[0][0].weight.grad is not None and net.map_head[-1].weight.grad is not None
    assert (net.map_head[-1].weight.grad[3:7].abs().flatten(1).sum(dim=1) > 0).all()
    assert net.project_x.score.weight.grad is not None and net.heat_y.weight.grad is not None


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
    torch.manual_seed(0)
    assert models.Project(2, 3, 4)(torch.rand(2, 2, 8, 5)).shape == (2, 4, 5)
