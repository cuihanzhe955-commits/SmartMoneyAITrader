"""Deterministic CPU checks for the realized-payoff coverage objective."""

import math

import numpy as np
import pytest
import torch

from scripts import spot_focusnet_model as base
from scripts import spot_paygate_model as m

TARGET_ROWS = (0, 1, 3, 5, 6, 7)
CONTEXT_ROWS = (2, 4)


def test_inherits_focusnet_interfaces_and_frozen_constants():
    for name in ("network", "labels", "metrics", "decode"):
        assert getattr(m, name) is getattr(base, name)
    for name in ("TARGETS", "UNIT", "WIDTH", "TEMPERATURE", "WEIGHT"):
        assert getattr(m, name) == getattr(base, name)


@pytest.mark.parametrize(
    ("output_shape", "outcome_shape"),
    [
        ((0, 12), (0, 6)),
        ((7, 12), (7, 6)),
        ((8, 11), (8, 6)),
        ((1, 8, 12), (8, 6)),
        ((8, 12), (7, 6)),
        ((8, 12), (8, 5)),
        ((8, 12), (1, 8, 6)),
    ],
)
def test_rejects_invalid_panels(output_shape, outcome_shape):
    with pytest.raises(ValueError):
        m.coverage_loss(torch, torch.zeros(output_shape), torch.zeros(outcome_shape))


def test_cash_outcomes_have_zero_loss_and_gradient():
    output = torch.linspace(-1.0, 1.0, 96, dtype=torch.float64)
    output = output.reshape(8, 12).requires_grad_()
    y = torch.full((8, 6), 77.0, dtype=output.dtype)
    y[list(TARGET_ROWS), 1] = 0.0

    term = m.coverage_loss(torch, output, y)
    (gradient,) = torch.autograd.grad(term, output)
    assert term.item() == 0.0
    assert torch.count_nonzero(gradient).item() == 0


def test_equal_predictions_have_opposite_and_payoff_scaled_gradients():
    output = torch.zeros((8, 12), dtype=torch.float64, requires_grad=True)
    y = output.new_zeros((8, 6))
    outcomes = output.new_tensor([1.0, -1.0, 3.0, -3.0, 0.0, 0.0])
    y[list(TARGET_ROWS), 1] = outcomes

    term = m.coverage_loss(torch, output, y)
    (gradient,) = torch.autograd.grad(term, output)

    torch.testing.assert_close(term, outcomes.abs().mean() * math.log(2))
    # At zero logits the derivative of the net score w.r.t. column 10 is 1/2.
    expected = output.new_zeros(8)
    expected[list(TARGET_ROWS)] = -outcomes / (4 * len(TARGET_ROWS) * m.TEMPERATURE)
    torch.testing.assert_close(gradient[:, 10], expected)


def test_extreme_logits_remain_finite():
    output = torch.zeros((8, 12), dtype=torch.float64)
    output[:, 7:10] = output.new_tensor([1000.0, 1000.0, -1000.0])
    output[:, 10:12] = -2000.0
    output.requires_grad_()
    y = torch.ones((8, 6), dtype=output.dtype)

    term = m.coverage_loss(torch, output, y)
    (gradient,) = torch.autograd.grad(term, output)
    assert torch.isfinite(term)
    assert term.item() > 0.0
    assert torch.isfinite(gradient).all()


def test_coverage_uses_only_realized_net_target_labels_and_parent_net_scores():
    output = torch.linspace(-0.4, 0.4, 16 * 12, dtype=torch.float64).reshape(16, 12)
    y = torch.from_numpy(base.labels(np.linspace(-300, 500, 16))).to(output.dtype)
    actual = y.reshape(2, 8, 6)[:, TARGET_ROWS, 1]
    net = base.selected_payoff(torch, output)
    zeros = torch.zeros_like(actual)
    expected = (actual.abs() * torch.logaddexp(zeros, -actual.sign() * net / m.TEMPERATURE)).mean()

    noisy_y = torch.full_like(y.reshape(2, 8, 6), 99.0)
    noisy_y[:, TARGET_ROWS, 1] = actual
    noisy_output = output.reshape(2, 8, 12).clone()
    noisy_output[:, CONTEXT_ROWS, :] = -99.0

    torch.testing.assert_close(m.coverage_loss(torch, output, y), expected)
    torch.testing.assert_close(
        m.coverage_loss(torch, noisy_output.reshape(16, 12), noisy_y.reshape(16, 6)),
        expected,
    )


def test_total_loss_composes_focusnet_and_weighted_coverage():
    output = torch.linspace(-0.4, 0.4, 16 * 12, dtype=torch.float64)
    output = output.reshape(16, 12).requires_grad_()
    y = torch.from_numpy(base.labels(np.linspace(-300, 500, 16)))

    parent = base.loss(torch, output, y)
    term = m.coverage_loss(torch, output, y)
    total = m.loss(torch, output, y)

    assert term.item() > 0.0
    torch.testing.assert_close(total, parent + m.WEIGHT * term)
    (total_grad,) = torch.autograd.grad(total, output)
    (parent_grad,) = torch.autograd.grad(parent, output)
    (term_grad,) = torch.autograd.grad(term, output)
    torch.testing.assert_close(total_grad, parent_grad + m.WEIGHT * term_grad)
