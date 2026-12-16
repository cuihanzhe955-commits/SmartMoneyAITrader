import numpy as np
import pytest
import torch

from scripts import spot_choice_model as choice
from scripts import spot_spread_model as spread
from scripts import spot_tide_model as tide


@pytest.mark.parametrize("net", [1.0, -1.0])
def test_zero_forecasts_split_total_weight_equally_with_cash(net):
    output = torch.zeros((8, 7), dtype=torch.float64)
    labels = torch.zeros((8, 6), dtype=torch.float64)
    labels[:, 1] = net
    utility = net - choice.DOWNSIDE * max(0, -net)

    assert choice.cash_loss(torch, output, labels).item() == pytest.approx(
        -utility / 2, abs=1e-14, rel=0
    )

    high_forecasts = output.clone()
    high_forecasts[:, 0] = 10
    high_forecasts[:, 1] = 5
    low_forecasts = high_forecasts.clone()
    low_forecasts[:, 0] = -10
    low_forecasts[:, 1:3] = high_forecasts[:, [2, 1]]
    high_loss = choice.cash_loss(torch, high_forecasts, labels).item()
    low_loss = choice.cash_loss(torch, low_forecasts, labels).item()
    neutral_loss = choice.cash_loss(torch, output, labels).item()
    if net > 0:
        assert high_loss < neutral_loss < low_loss < 0
    else:
        assert 0 < low_loss < neutral_loss < high_loss


def test_cash_gradients_rank_gains_and_losses_within_each_group_only():
    output = torch.zeros((16, 7), dtype=torch.float64, requires_grad=True)
    labels = torch.zeros((16, 6), dtype=torch.float64)
    labels[[0, 1], 1] = torch.tensor([1.0, -1.0], dtype=labels.dtype)
    original = choice.cash_loss(torch, output, labels)
    (gradient,) = torch.autograd.grad(original, output)
    assert gradient[0, 0] < 0 < gradient[1, 0]

    changed = output.detach().clone()
    excluded = [2, 4, 10, 12]
    changed[excluded] = 300
    labels[excluded, 1] = 200
    assert choice.cash_loss(torch, changed, labels).item() == original.item()
    assert torch.count_nonzero(gradient[excluded]).item() == 0

    changed[8, 0] = 8
    labels[8, 1] = -4
    changed.requires_grad_()
    revised = choice.cash_loss(torch, changed, labels)
    (revised_gradient,) = torch.autograd.grad(revised, changed)
    assert revised.item() != original.item()
    torch.testing.assert_close(revised_gradient[:8], gradient[:8], rtol=0, atol=0)


@pytest.mark.parametrize("gross", [0.0, 100.0])
def test_auxiliary_utility_consumes_after_cost_labels_once(gross):
    labels = torch.tensor(choice.labels(np.full(8, gross)), dtype=torch.float64)
    output = torch.zeros((8, 7), dtype=torch.float64)
    net = tide.after_cost(gross) / spread.UNIT
    utility = net - choice.DOWNSIDE * max(0, -net)

    torch.testing.assert_close(labels[:, 1], torch.full_like(labels[:, 1], net))
    assert choice.cash_loss(torch, output, labels).item() == pytest.approx(-utility / 2)


@pytest.mark.parametrize(
    ("output_shape", "label_shape"),
    [
        ((0, 7), (0, 6)),
        ((7, 7), (7, 6)),
        ((8, 6), (8, 6)),
        ((8, 7), (8, 5)),
        ((8, 7), (16, 6)),
    ],
)
def test_losses_reject_incomplete_groups(output_shape, label_shape):
    output = torch.zeros(output_shape)
    labels = torch.zeros(label_shape)
    for loss in (choice.cash_loss, choice.loss):
        with pytest.raises(ValueError):
            loss(torch, output, labels)


def test_supervised_objective_is_retained_and_one_optimizer_step_is_finite():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        network = choice.network(torch)
    optimizer = torch.optim.SGD(network.parameters(), lr=1e-3)
    features = torch.zeros((16, choice.WIDTH))
    features[::2] = 0.05
    labels = torch.from_numpy(choice.labels(np.linspace(-300, 400, 16)))
    output = network(features)
    baseline = spread.loss(torch, output, labels)
    auxiliary = choice.cash_loss(torch, output, labels)
    before = choice.loss(torch, output, labels)
    torch.testing.assert_close(before, baseline + choice.WEIGHT * auxiliary)
    assert torch.isfinite(before).item()

    optimizer.zero_grad()
    before.backward()
    assert all(
        param.grad is not None and torch.isfinite(param.grad).all()
        for param in network.parameters()
    )
    optimizer.step()

    after = choice.loss(torch, network(features), labels)
    assert torch.isfinite(after).item()
    assert after.item() < before.item()
