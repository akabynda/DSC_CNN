"""The three readers of plots with several events on each curve: their matching, losses, decoding and scoring."""
import itertools

import numpy as np
import pandas as pd
import pytest
import torch

import common
import gen_events
import gen_multi
import models
import train_events
from models import MAX_ANSWERS, TAG_SIZE


@pytest.fixture
def plots(monkeypatch, tmp_path):
    monkeypatch.setattr(gen_events, "ROOT", tmp_path)
    monkeypatch.setattr(common, "DATA", tmp_path / "data")
    real = gen_multi.plot_factors

    def load(seeds, **fixed):
        monkeypatch.setattr(gen_multi, "plot_factors", lambda s: {**real(s), **fixed})
        rows = [r for s in seeds for r in gen_events.make_one(("t", s))]
        (tmp_path / "data/t").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(tmp_path / "data/t/labels.csv", index=False)
        return train_events.load_events("t")

    return load


def tags_of(curve):
    return 2 * np.eye(TAG_SIZE, dtype=np.float32)[curve]  # squared distance 8 between curves


def ideal_slots(d, nested):
    """What a perfect reader with slots would output (logits of +-5 for the yes/no heads). Flat: slots in a shuffled
    order. Nested: each curve in a block of its own, with the blocks in a shuffled order."""
    t = models.event_targets(d)
    rng = np.random.default_rng(0)
    plots = len(t["present"])
    slot = np.stack([rng.permutation(MAX_ANSWERS) for _ in range(plots)])
    number = d.groupby("seed", sort=False).cumcount().to_numpy()
    if nested:
        blocks = np.stack([rng.permutation(common.MAX_CURVES) for _ in range(plots)])
        slot = np.zeros((plots, MAX_ANSWERS), dtype=int)
        slot[d.plot_id, number] = blocks[d.plot_id, d.curve] * common.MAX_EVENTS + d.event_number
        used = [set(slot[b, number[d.plot_id == b]]) for b in range(plots)]
        for b in range(plots):  # the padding rows take the slots left over
            rest = [s for s in range(MAX_ANSWERS) if s not in used[b]]
            slot[b, (d.plot_id == b).sum():] = rest
    o = {"exists": 10 * t["present"] - 5, "event_frac": t["event_frac"], "onset_frac": t["onset_frac"],
         "log_area": t["log_area"] - models.LOG_AREA_CENTER, "is_step": 10 * t["is_step"] - 5,
         "visual_up": 10 * t["visual_up"] - 5, "tag": tags_of(t["curve"])}
    out = {q: np.zeros_like(v) for q, v in o.items()}
    for q in o:
        np.put_along_axis(out[q], slot[(...,) + (None,) * (o[q].ndim - 2)], o[q], axis=1)
    return {**out, "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}


def ideal_map(t, h=96, w=160):
    """The map a perfect PointNet would output for targets t (tensors)."""
    plots = t["present"].shape[0]
    m = torch.zeros(plots, 7 + TAG_SIZE, h, w)
    m[:, 0] = -20.0
    row, col = models.point_cells(t, h, w)
    for b, e in zip(*torch.nonzero(t["present"] > 0, as_tuple=True)):
        r, c = row[b, e], col[b, e]
        v = m[b, :, r, c]
        v[0] = 20.0
        v[1] = t["event_frac"][b, e] * w - c - 0.5
        v[2] = (1 - t["point_y"][b, e]) * h - r - 0.5
        v[3] = ((c + 0.5) / w - t["onset_frac"][b, e]) / 0.1
        v[4] = t["log_area"][b, e] - models.LOG_AREA_CENTER
        v[5] = 40 * t["is_step"][b, e] - 20
        v[6] = 40 * t["visual_up"][b, e] - 20
        v[7:] = torch.as_tensor(tags_of(t["curve"][b, e].numpy()))
    return m


def map_readings(d):
    t = {q: torch.as_tensor(v) for q, v in models.event_targets(d).items()}
    o = {"map": ideal_map(t), "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}
    r = models.to_numpy_readings({**models.find_points(o), "x_ticks": o["x_ticks"], "y_ticks": o["y_ticks"]})
    r["plot"] = r["plot"].astype(np.int64)
    return r


def results(arch, d, r, threshold=None):
    pred, _ = train_events.answers_of(arch, r, d, threshold)
    aligned = models.align_answers(d, pred)
    return pred, aligned, train_events.plot_results(d, pred, aligned)


@pytest.mark.parametrize("arch", ["flat", "nested", "map"])
def test_ideal_outputs_give_the_right_values_and_curves(plots, arch):
    d = plots(range(7000, 7016), layout="stacked")
    assert d.n_events.max() == 3 and d.n_curves.max() == 3
    r = map_readings(d) if arch == "map" else ideal_slots(d, arch == "nested")
    pred, aligned, p = results(arch, d, r, 0.5 if arch == "map" else None)
    assert p.all_right.all()
    assert p.curves_right.all() and (p.pairs == p.pairs_right).all()
    m = common.metrics(d, aligned)
    assert m["type"] == 1 and m["dH_pass"] == 1 and m["onset_C_mae"] < 2e-3 and m["peak_C_mae"] < 2e-3 and m["tg_mae"] < 2e-3


def test_a_wrong_curve_fails_the_grouping_and_not_the_values(plots):
    d = plots(range(7100, 7110), n_curves=2, layout="stacked")
    r = ideal_slots(d, nested=False)
    b = d.groupby("plot_id").curve.size().idxmax()
    on = np.flatnonzero(r["exists"][b] > 0)
    other = r["tag"][b, on[0]] * 0
    other[-1] = 2.0  # a tag on no curve of the plot: this event stands alone
    r["tag"][b, on[0]] = other
    _, _, p = results("flat", d, r)
    assert not p.grouped[b] and not p.all_right[b] and p.pairs_right[b] < p.pairs[b]
    assert p.values_right[b] and p.count_right[b]
    assert p.drop(b).all_right.all()


def test_a_missing_answer_and_an_extra_one_fail_the_count(plots):
    d = plots(range(7200, 7206), n_curves=2, layout="stacked")
    r = ideal_slots(d, nested=False)
    lost, extra = 0, 1
    r["exists"][lost, np.flatnonzero(r["exists"][lost] > 0)[0]] = -5
    r["exists"][extra, np.flatnonzero(r["exists"][extra] < 0)[0]] = 5
    _, aligned, p = results("flat", d, r)
    assert p.count_right.tolist() == [False, False] + [True] * 4
    assert not p.all_right[lost] and not p.all_right[extra]
    assert aligned.type_id[d.plot_id == lost].isna().sum() == 1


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


def test_assign_nested_finds_the_cheapest_allowed_pairing():
    """Independent answer: try all the ways to give each curve its own block, and each event its own slot in that block."""
    rng = np.random.default_rng(0)
    present = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0]])
    curve = np.array([[0, 0, 0, 1, 1, 0, 0, 0, 0]])
    for _ in range(20):
        cost = rng.uniform(0, 1, (1, 9, 9))
        chosen = models.assign_nested(cost, present, curve)
        best = np.inf
        for a, b in itertools.permutations(range(3), 2):
            for s0 in itertools.permutations(range(3), 3):
                for s1 in itertools.permutations(range(3), 2):
                    total = sum(cost[0, 3 * a + s, e] for s, e in zip(s0, [0, 1, 2]))
                    best = min(best, total + sum(cost[0, 3 * b + s, e] for s, e in zip(s1, [3, 4])))
        assert cost[chosen].sum() == pytest.approx(best)
        assert chosen.sum() == 5
        slots, events = chosen[0].nonzero()
        assert len({s // 3 for s, e in zip(slots, events) if e < 3}) == 1
        assert len({s // 3 for s, e in zip(slots, events) if e >= 3}) == 1


def tiny_targets():
    """One plot: curve 0 with two events, curve 1 with one."""
    k = MAX_ANSWERS
    def row(*v):
        return torch.tensor([list(v) + [0.0] * (k - len(v))])
    return {"present": row(1.0, 1.0, 1.0), "event_frac": row(0.3, 0.6, 0.5), "onset_frac": row(0.28, 0.58, 0.48),
            "log_area": row(-1.0, -1.5, -1.2), "is_step": row(0.0, 0.0, 0.0), "visual_up": row(1.0, 0.0, 1.0),
            "curve": torch.tensor([[0, 0, 1] + [0] * (k - 3)]), "point_y": row(0.7, 0.3, 0.5),
            "x_ticks": torch.tensor([[0.2, 0.8]]), "y_ticks": torch.tensor([[0.2, 0.8]])}


def slot_outputs(t, slots):
    """Outputs with each true event in the given slot, and the other slots switched off."""
    k = MAX_ANSWERS
    o = {q: torch.zeros(1, k) for q in ("event_frac", "onset_frac", "log_area", "is_step", "visual_up")}
    o["exists"] = torch.full((1, k), -20.0)
    for e, s in enumerate(slots):
        o["event_frac"][0, s], o["onset_frac"][0, s] = t["event_frac"][0, e], t["onset_frac"][0, e]
        o["log_area"][0, s] = t["log_area"][0, e] - models.LOG_AREA_CENTER
        o["is_step"][0, s], o["visual_up"][0, s] = 40 * t["is_step"][0, e] - 20, 40 * t["visual_up"][0, e] - 20
        o["exists"][0, s] = 20.0
    return {**o, "x_ticks": t["x_ticks"], "y_ticks": t["y_ticks"]}


def test_nested_loss_needs_a_block_per_curve_in_any_order():
    t = tiny_targets()
    for slots in ([0, 1, 3], [7, 6, 2], [4, 5, 8]):  # curve 0 in one block, and curve 1 in another
        loss, _ = models.nested_loss(slot_outputs(t, slots), t)
        assert loss.item() == pytest.approx(0, abs=1e-5)
    # Curve 0 spread over two blocks: the event in the wrong block can't be matched to its right answer
    assert models.nested_loss(slot_outputs(t, [0, 3, 6]), t)[0].item() > 1


def test_flat_loss_takes_any_order_and_teaches_tags():
    t = tiny_targets()
    for slots in ([0, 1, 2], [8, 3, 5]):
        o = slot_outputs(t, slots)
        o["tag"] = torch.zeros(1, MAX_ANSWERS, TAG_SIZE)
        o["tag"][0, slots[2], 0] = 2.0  # the event of curve 1 apart
        loss, terms = models.flat_loss(o, t)
        assert terms["tag"].item() < 0.01 and loss.item() < 0.01
    o["tag"] = torch.zeros(1, MAX_ANSWERS, TAG_SIZE)  # all three tags alike: two of three pairs are wrong
    assert models.flat_loss(o, t)[1]["tag"].item() > 3


def test_tags_do_not_depend_on_the_names_of_the_curves():
    tag = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [9.0, 9.0]]])
    on = torch.tensor([[True, True, True, False]])
    a = models.tag_loss(tag, torch.tensor([[0, 0, 1, 0]]), on)
    b = models.tag_loss(tag, torch.tensor([[2, 2, 0, 0]]), on)
    assert a.item() == pytest.approx(b.item()) and a.item() < 0.01
    assert models.tag_loss(tag, torch.tensor([[0, 1, 1, 0]]), on).item() > 3


def test_group_by_tags_within_each_plot():
    plot = np.array([0, 0, 0, 0, 1, 1, 2])
    tags = np.array([[0.0, 0], [0.1, 0], [3, 3], [9, 9], [0, 0], [5, 5], [1, 1]])
    exists = np.array([True, True, True, False, True, True, True])
    g = models.group_by_tags(plot, tags, exists)
    assert g[0] == g[1] and g[2] != g[0] and g[3] == -1
    assert g[4] != g[5] and g[6] == 0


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


def test_find_points_reads_what_the_map_says():
    t = tiny_targets()
    p = models.find_points({"map": ideal_map(t)})
    assert sorted(p["event_frac"].tolist()) == pytest.approx([0.3, 0.5, 0.6], abs=1e-5)
    assert sorted(p["point_y"].tolist()) == pytest.approx([0.3, 0.5, 0.7], abs=1e-5)
    assert (p["score"] > 0.999).all()
    assert len(models.find_points({"map": torch.full((1, 15, 96, 160), -20.0)})["plot"]) == 0


def test_point_net_shapes_range_and_gradients():
    net = models.PointNet()
    o = net({"image": torch.rand(2, 3, 384, 640)})
    assert o["map"].shape == (2, 7 + TAG_SIZE, 96, 160)
    assert o["x_ticks"].shape == (2, 2) and o["y_ticks"].shape == (2, 2)
    assert torch.sigmoid(o["map"][:, 0]).mean() < 0.5
    t = {q: torch.cat([v, v]) for q, v in tiny_targets().items()}
    models.point_loss(o, t)[0].backward()
    assert net.e1[0][0].weight.grad is not None and net.map_head[-1].weight.grad is not None
    assert net.project_x.score.weight.grad is not None and net.heat_y.weight.grad is not None


def test_slot_net_with_tags_shapes_and_gradients():
    net = models.SetNet(k=MAX_ANSWERS, tag=TAG_SIZE)
    o = net({"image": torch.rand(2, 3, 384, 640)})
    assert o["tag"].shape == (2, MAX_ANSWERS, TAG_SIZE) and o["exists"].shape == (2, MAX_ANSWERS)
    t = {q: torch.cat([v, v]) for q, v in tiny_targets().items()}
    models.flat_loss(o, t)[0].backward()
    assert net.head[-1].weight.grad is not None
    assert "tag" not in models.SetNet(k=MAX_ANSWERS)({"image": torch.rand(2, 3, 384, 640)})
