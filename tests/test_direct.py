"""Direct physical readings on hand-written examples, including empty images."""
import csv
import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image

from cnn_reader import direct as d
from cnn_reader import direct_predict
from cnn_reader.direct_train import paired_split, split_plots


def examples():
    # x, height, type, peak/Tg, two interchangeable boundaries, enthalpy in J/g.
    return [np.array([[.25, .75, 0, 100, 95, 105, 10],
                      [.75, .25, 2, 200, 190, 210, np.nan]], dtype=float),
            np.empty((0, 7))]


def ideal():
    events = examples()
    scale = d.Scale.fit(events)
    target = d.targets(events, scale)
    m = torch.zeros(2, 11, 4, 4)
    m[:, 0] = -20
    for j in (0, 1):
        x, y = events[0][j, :2]
        c, r = int(x * 4), int((1 - y) * 4)
        p = m[0, :, r, c]
        p[0] = p[3 + int(events[0][j, d.KIND])] = 20
        p[1:3] = -.5
        p[6:9] = target["temp"][0, j]
        p[9] = target["heat"][0, j]
        p[10] = 20
    return events, scale, target, m


def test_adjacent_scores_decode_independently_including_threshold():
    _, scale, _, m = ideal()
    m[0, 0, 0, 0] = 0
    m[0, 0, 1, 2] = 1
    answers = d.predict(m, scale, threshold=.5)
    assert answers[1].shape == (0, 9)
    np.testing.assert_allclose(answers[0][:, d.SCORE], [.5, 1., 1 / (1 + np.exp(-1)), 1.])


def test_direct_ideal_and_permuted_answers_have_same_loss_and_metrics():
    events, scale, target, m = ideal()
    assert d.direct_loss(m, target)[0].item() < .001
    m[0, 7:9, 1, 1] = m[0, 7:9, 1, 1].flip(0)
    assert d.direct_loss(m, target)[0].item() < .001
    answer = d.predict(m, scale)
    assert answer[1].shape == (0, 9)
    assert np.isnan(answer[0][1, d.HEAT])
    score = d.metrics(events, answer, .5)
    assert score["f1"] == 1 and score["all_pass"] == score["pair_pass"] == 2
    assert score["dH_pass"] == 1 and score["center_mae"] == 0
    baseline = d.metrics(events, answer, .5, d.median_prediction(events))
    assert baseline["center_mae"] == 50 and baseline["f1"] == score["f1"]


def test_empty_supervision_uses_background_only():
    events, scale, _, _ = ideal()
    m = torch.zeros(1, 11, 4, 4, requires_grad=True)
    loss, terms = d.direct_loss(m, d.targets(events[1:], scale))
    assert loss == terms["heatmap"] and loss > 0
    loss.backward()
    assert m.grad[:, 0].abs().sum() > 0 and not m.grad[:, 1:].any()


def test_missing_and_duplicate_detections_are_penalized():
    events, scale, _, m = ideal()
    predictions = d.predict(m, scale)
    predictions[0][1] = predictions[0][0]
    score = d.metrics(events, predictions, .5)
    assert score["matched"] == 1 and score["f1"] == .5 and score["center_pass"] == 1
    score = d.metrics(events, predictions, 2)
    assert score["matched"] == score["pair_pass"] == 0 and score["center_mae"] is None


def test_unmatched_and_step_heat_answers_count_even_if_all_real_peaks_abstain():
    events, scale, _, m = ideal()
    events[0][0, d.HEAT] = np.nan
    m[0, 10, 1, 1] = -1
    predictions = d.predict(m, scale)
    predictions[0][1, [d.KIND, d.HEAT]] = [0, 8]  # a step classified as a peak
    extra = predictions[0][1].copy()
    extra[d.X] = 0.9
    low = extra.copy()
    low[d.SCORE] = 0.2
    predictions[1] = np.stack((extra, low))  # no real events here
    report = d.metrics(events, predictions, .5)
    assert report["hidden_answered"] == 0 and report["hidden_refusal"] == 1
    assert report["dH_reported"] == report["plots_with_dH"] == report["dH_outside_matched_peaks"] == 2


def test_cell_matching_does_not_consult_physical_values_and_limits_are_inclusive():
    truth, scale, _, m = ideal()
    predictions = d.predict(m, scale)
    predictions[0][0, d.X] += 1 / 160
    predictions[0][0, d.Y] -= 1 / 96
    predictions[0][0, [d.CENTER, d.A, d.B, d.HEAT]] = [102, 97, 103, 11]
    score = d.metrics(truth, predictions, .5)
    assert score["matched"] == score["pair_pass"] == score["center_pass"] == 2
    assert score["dH_pass"] == 1
    predictions[0][0, d.HEAT] = 100
    predictions[0][0, d.A] = 98
    score = d.metrics(truth, predictions, .5)
    assert score["matched"] == 2 and score["pair_pass"] == 1 and score["dH_pass"] == 0
    predictions[0][0, d.X] += .01 / 160
    assert d.metrics(truth, predictions, .5)["matched"] == 1


def test_split_keeps_empty_plots_and_rejects_duplicate_images(tmp_path):
    records = []
    for seed in [11, 12, 10]:
        path = tmp_path / f"{seed}.png"
        Image.new("RGB", (20, 10), color=(0, seed, seed)).save(path)
        records.append(dict(seed=seed, path=path.name, image=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                            curves=[dict(index=0, mass_mg=10)], title="10 mg, 10 K/min"))
    manifest = tmp_path / "plots.jsonl"
    manifest.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    row = dict(seed=11, path="11.png", event="melting", img_W=20, img_H=10, peak_x=10, peak_y=7, peak_C=127,
               start_C=122, end_C=130, dH=20, panel=0, curve=0, y_unit="mW")
    with (tmp_path / "labels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, row)
        writer.writeheader()
        writer.writerow(row)
    train, val, test = split_plots(d.read_plots(tmp_path), 1, 1, 1)
    assert train[0].seed == 10 and train[0].events.shape == (0, 7) and test[0].seed == 12
    np.testing.assert_allclose(val[0].events, [[.5, .3, 0, 127, 122, 130, 20]])
    assert d.pixels(val[0]).shape == (384, 640, 3)
    with pytest.raises(ValueError, match="Expected hidden"):
        d.read_plots(tmp_path, require_hidden=True)
    extra = d.Plot(seed=11, path=val[0].path, digest="another", events=val[0].events.copy())
    extra.events[:, d.HEAT] = np.nan
    paired = paired_split((train, val, test), [extra])
    assert [[q.seed for q in g] for g in paired] == [[10], [11, 11], [12]]
    with pytest.raises(ValueError, match="repeated paired"):
        paired_split((train, val, test), [val[0]])
    extra.events[0, d.CENTER] += 1
    with pytest.raises(ValueError, match="Different physical events"):
        paired_split((train, val, test), [extra])
    records[0]["image"] = records[1]["image"]
    manifest.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        d.read_plots(tmp_path)


def test_missing_scale_trains_abstention_but_gives_no_regression_gradient():
    events, scale, _, m = ideal()
    events[0][0, d.HEAT] = np.nan
    expected = d.targets(events, scale)
    m[0, 10, 1, 1] = -1
    m[0, 9, 1, 1] = 8
    m.requires_grad_()
    loss, terms = d.direct_loss(m, expected)
    loss.backward()
    assert terms["dH"] == 0 and m.grad[0, 9, 1, 1] == 0
    assert m.grad[0, 10, 1, 1] > 0 and m.grad[0, 10, 3, 3] == 0
    answer = d.predict(m, scale)
    assert d.reading(answer[0][0])["dH_J_g"] is None
    report = d.metrics(events, answer, .5)
    assert report["hidden_refusal"] == 1 and report["visible_refusal"] is None and report["all_pass"] == 2
    answer[0][0, d.HEAT] = 22
    assert d.metrics(events, answer, .5)["hidden_answered"] == 1


@pytest.mark.parametrize("bad", [100, -200, float("nan")])
def test_invalid_heat_cannot_count_as_correct_abstention(bad):
    _, scale, _, m = ideal()
    m[0, 9, 1, 1] = bad
    with pytest.raises(FloatingPointError, match="Invalid physical reading"):
        d.predict(m, scale)


def test_pilot_mass_association_requires_a_unique_legend_style_or_shared_mass():
    curves = [dict(index=i, label=str(i + 1), color="blue", mass_mg=i + 1) for i in range(3)]
    curves[2]["color"] = "red"
    panel = dict(curves=curves, title="1, 2, 3 mg", layout=dict(legend=False), mutators={})
    assert d.legible_masses(panel) == set()
    panel["layout"]["legend"] = True
    assert d.legible_masses(panel) == {2}
    panel["mutators"]["curve-dash"] = dict(applied=True, line=["dotted", "solid", "solid"])
    assert d.legible_masses(panel) == {0, 1, 2}
    panel["layout"]["legend"] = False
    for curve in curves:
        curve["mass_mg"] = 1
    assert d.legible_masses(panel) == {0, 1, 2}


def test_network_image_only_forward_and_gradients():
    torch.manual_seed(0)
    net = d.DirectNet()
    m = net(torch.rand(2, 3, 64, 96))
    assert m.shape == (2, 11, 16, 24)
    events = examples()
    loss, _ = d.direct_loss(m, d.targets(events, d.Scale.fit(events)))
    loss.backward()
    assert (net.map_head[-1].weight.grad.abs().flatten(1).sum(dim=1) > 0).all()


def test_image_inference_needs_only_checkpoint_and_raster(tmp_path, monkeypatch):
    _, scale, _, m = ideal()
    m[0, 10, 1, 1] = -1

    class FixedNet(torch.nn.Module):
        def forward(self, image):
            assert tuple(image.shape) == (1, 3, 384, 640) and image.max() == 0
            assert not self.training and not torch.is_grad_enabled()
            return m[:1]

    monkeypatch.setattr(direct_predict, "DirectNet", FixedNet)
    checkpoint = tmp_path / "best.pt"
    torch.save(dict(model={}, scale=vars(scale), threshold=0.5), checkpoint)
    path = tmp_path / "plot.png"
    Image.new("RGB", (50, 80), "white").save(path)
    result, = direct_predict.read_images(checkpoint, [path])
    assert result["path"] == str(path)
    peak, step = result["events"]
    assert peak["boundaries_C"] == pytest.approx([95, 105])
    assert peak["dH_J_g"] is None and peak["dH_probability"] < 0.5
    assert step["event"] == "glass_transition" and step["dH_probability"] is None
    json.dumps(result, allow_nan=False)
