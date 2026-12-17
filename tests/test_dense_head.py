"""Point-map scale, target support and ignored-anchor gradients on synthetic labels."""
import pytest
import torch

from cnn_reader import models
from .test_event_nets import ideal_map, tiny_targets


@pytest.mark.parametrize("scale", [1, 2])
def test_head_interleaves_subcells_per_channel_with_independent_heat_logits(scale):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        net = models.PointNet(map_scale=scale).eval()
    head = net.map_head[-1]
    n = scale ** 2
    with torch.no_grad():
        assert head.bias.shape == (n * (10 + models.TAG_SIZE),)
        assert (head.bias[:n] == -2.19).all() and (head.bias[n:] != -2.19).all()
        head.weight.zero_()
        head.bias.copy_(torch.arange(len(head.bias)))
        out = net({"image": torch.zeros(1, 3, 384, 640)})
    assert out["map"].shape == (1, 10 + models.TAG_SIZE, scale * 96, scale * 160)
    for r in range(scale):
        for c in range(scale):
            channels = out["map"][0, :, r::scale, c::scale]
            assert (channels == head.bias[r * scale + c::n, None, None]).all()


def test_map_scale_is_explicit_and_default_baseline_is_compatible():
    for scale in (0, 3, 1.5, True):
        with pytest.raises(ValueError, match="map_scale"):
            models.PointNet(map_scale=scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        default = models.PointNet()
        torch.manual_seed(7)
        explicit = models.PointNet(map_scale=1)
    weights = default.state_dict()
    assert sum(p.numel() for p in default.parameters()) == 11_879_462
    assert weights["map_head.5.weight"].shape == (10 + models.TAG_SIZE, 128, 1, 1)
    assert all(torch.equal(value, weights[k]) for k, value in explicit.state_dict().items())
    explicit.load_state_dict(weights, strict=True)


def test_both_heads_preserve_the_same_training_order_and_backbone_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        base = models.PointNet()
        orders = [torch.randperm(10000) for _ in range(8)]
        torch.manual_seed(0)
        dense = models.PointNet(map_scale=2)
        for expected in orders:
            assert torch.equal(torch.randperm(10000), expected)
        weights = dense.state_dict()
        for key, value in base.state_dict().items():
            if not key.startswith("map_head.5."):
                assert torch.equal(weights[key], value)


@pytest.mark.parametrize("scale", [1, 2])
def test_dense_map_decodes_image_fractions_and_boundary_offsets(scale):
    t = tiny_targets()
    out = {"map": ideal_map(t, h=96 * scale, w=160 * scale)}
    detected = models.find_points(out)
    order = detected["event_frac"].argsort()
    expected = torch.where(t["present"][0] > 0)[0]
    expected = expected[t["event_frac"][0, expected].argsort()]
    for field in ("event_frac", "point_y", "boundaries"):
        torch.testing.assert_close(detected[field][order], t[field][0, expected])


@pytest.mark.parametrize("scale", [1, 2])
def test_heat_matches_full_gaussians_including_float32_tails_and_image_edges(scale):
    h, w = 96 * scale, 160 * scale
    row = torch.tensor([[0, h - 1, 50, 50, 22], [15, 2, h - 1, 32, 90]])
    col = torch.tensor([[0, w - 1, 60, 60, 5], [30, 2, 79, 45, 80]])
    present = torch.tensor([[1., 1., 0., 1., 0.], [0., 0., 0., 0., 0.]])
    y = torch.arange(h)[None, None, :, None] - row[..., None, None]
    x = torch.arange(w)[None, None, None, :] - col[..., None, None]
    weight = torch.exp(-.5 * (x.square() + y.square()))
    expected = (weight * present[..., None, None]).amax(dim=1)
    actual = models.point_heat(row, col, present, h, w)
    assert torch.equal(actual, expected)
    assert actual[0, 0, 14] > 0 and actual[0, 0, 15] == 0


def test_heat_empty_batch_of_event_lists_is_all_zero():
    row = torch.empty(2, 0, dtype=torch.long)
    assert torch.equal(models.point_heat(row, row, row.float(), 5, 6), torch.zeros(2, 5, 6))


def _targets(rows, cols, present, ignored, h, w):
    zeros = torch.zeros(1, len(rows))
    return dict(event_frac=(torch.tensor([cols]) + .5) / w, point_y=1 - (torch.tensor([rows]) + .5) / h,
                boundaries=torch.zeros(1, len(rows), 2, 2), present=torch.tensor([present], dtype=torch.float32),
                ignored=torch.tensor([ignored]), is_step=zeros, visual_up=zeros, curve=zeros.long(), log_area=zeros)


@pytest.mark.parametrize("scale", [1, 2])
def test_hidden_anchors_have_no_negative_heat_or_regression_gradient(scale):
    h, w = 96 * scale, 160 * scale
    # Masked padding at the same cell must not erase the hidden marker.
    t = _targets([20, 20, h - 1], [80, 80, 0], [0, 0, 0], [True, False, True], h, w)
    m = torch.zeros(1, 10 + models.TAG_SIZE, h, w, requires_grad=True)
    loss, terms = models.point_loss({"map": m}, t)
    loss.backward()
    expected = torch.ones(h, w, dtype=torch.bool)
    expected[20-scale:21+scale, 80-scale:81+scale] = False
    expected[h-1-scale:, :1+scale] = False
    assert torch.equal(m.grad[0, 0] > 0, expected)
    assert not m.grad[0, 0][~expected].any()
    assert not m.grad[:, 1:].any()
    assert loss == terms["heat"]


@pytest.mark.parametrize("scale", [1, 2])
def test_visible_anchor_beats_an_ignored_anchor_in_same_or_nearby_cell(scale):
    h, w = 96 * scale, 160 * scale
    t = _targets([20, 20, 20], [80, 80, 80 + scale], [0, 1, 1], [1., 0., 0.], h, w)
    m = torch.zeros(1, 10 + models.TAG_SIZE, h, w, requires_grad=True)
    loss, _ = models.point_loss({"map": m}, t)
    loss.backward()
    assert m.grad[0, 0, 20, 80] < 0 and m.grad[0, 0, 20, 80 + scale] < 0
    assert m.grad[0, 0, 20, 79] == 0
    assert m.grad[0, 3:7, 20, 80].abs().sum() > 0
    t["ignored"].zero_()
    unmasked = models.point_loss({"map": m}, t)[0]
    del t["ignored"]
    assert unmasked == models.point_loss({"map": m}, t)[0]
