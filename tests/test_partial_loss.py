"""A hidden coordinate must have no influence on the loss or on the gradient."""
import pytest
import torch

from cnn_reader.models import X_SCALE, Y_SCALE, boundary_loss, point_loss, TAG_SIZE


@pytest.mark.parametrize("reverse_truth", (True, False))
@pytest.mark.parametrize("reverse_prediction", (True, False))
def test_one_point_uses_better_whole_prediction_and_only_that_gradient(reverse_truth, reverse_prediction):
    pred = torch.tensor([[[[1 / X_SCALE, 0.], [0., 2 / Y_SCALE]]]], dtype=torch.float64)
    target = torch.tensor([[[[0., 0.], [3., -9.]]]], dtype=torch.float64)
    enabled = torch.tensor([[[True, False]]])
    if reverse_truth:
        target, enabled = target.flip(-2), enabled.flip(-1)
    if reverse_prediction:
        pred = pred.flip(-2)
    pred.requires_grad_()
    loss = boundary_loss(pred, target, torch.ones((1, 1)), enabled)
    # Smooth L1(1) = 0.5. Both coordinates belong to the same point.
    assert loss.item() == pytest.approx(.25)
    loss.backward()
    gradient = pred.grad.flip(-2) if reverse_prediction else pred.grad
    assert gradient.flatten().tolist() == pytest.approx([X_SCALE / 2, 0, 0, 0])
    target[~enabled] = torch.nan
    assert boundary_loss(pred, target, torch.ones((1, 1)), enabled).item() == loss.item()


def test_mixed_batch_averages_per_event_and_skips_empty_and_ignored_events():
    pred = torch.zeros((1, 4, 2, 2), dtype=torch.float64, requires_grad=True)
    target = torch.zeros_like(pred)
    target[:, :, 0, 0] = 1 / X_SCALE
    target[:, 1, 1, 0] = -1 / X_SCALE
    enabled = torch.tensor([[[True, True], [True, False], [False, False], [True, True]]])
    on = torch.tensor([[1., 1., 1., 0.]])
    actual = boundary_loss(pred, target, on, enabled)
    assert actual.item() == pytest.approx((.125 + .25) / 2)
    actual.backward()
    assert not pred.grad[:, 2:].any()
    assert boundary_loss(pred, target, on, torch.zeros_like(enabled)).item() == 0
    assert boundary_loss(pred, target, on, torch.ones_like(enabled)) == boundary_loss(pred, target, on)


def test_single_point_tie_break_is_independent_of_prediction_order():
    for sign in (-1, 1):
        x = sign / X_SCALE
        pred = torch.tensor([[[x, 0.], [-x, 0.]]], dtype=torch.float64, requires_grad=True)
        value = boundary_loss(pred, torch.zeros_like(pred), torch.ones(1), torch.tensor([[False, True]]))
        value.backward()
        assert pred.grad[0, int(sign > 0), 0].item() == pytest.approx(-X_SCALE / 2)
        assert not pred.grad[0, int(sign < 0)].any()


def test_point_map_trains_on_one_boundary_without_a_pair_or_area():
    t = dict(present=torch.ones(1, 1), event_frac=torch.tensor([[.5]]), point_y=torch.tensor([[.5]]),
             is_step=torch.zeros(1, 1), visual_up=torch.ones(1, 1), curve=torch.zeros(1, 1),
             boundaries=torch.tensor([[[[.25, .6], [.75, .6]]]]),
             boundary_valid=torch.zeros(1, 1), endpoint_valid=torch.tensor([[[True, False]]]),
             log_area=torch.ones(1, 1), area_valid=torch.zeros(1, 1))
    m = torch.zeros(1, 10 + TAG_SIZE, 4, 4, requires_grad=True)
    with torch.no_grad():
        m[0, 5, 2, 2] = 2.
    loss, terms = point_loss({"map": m}, t)
    assert terms["area"] == 0 and terms["boundary"] > 0
    loss.backward()
    assert m.grad[0, 3:5].abs().sum() > 0
    assert not m.grad[0, 5:8].any()
