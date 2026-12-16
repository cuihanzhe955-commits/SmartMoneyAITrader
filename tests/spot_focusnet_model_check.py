"""Deterministic CPU checks for the FocusNet calibration objective."""

import math

import numpy as np
import pytest
import torch

from scripts import spot_conditional_model as conditional
from scripts import spot_focusnet_model as focusnet
from scripts import spot_tide_model as tide

TARGET_ROWS = (0, 1, 3, 5, 6, 7)
CONTEXT_ROWS = (2, 4)


def test_zero_edge_splits_weight_equally_between_cash_and_coins():
    scores = torch.zeros((2, 6), dtype=torch.float64)

    weights = focusnet.focus_weights(torch, scores)

    torch.testing.assert_close(weights, torch.full_like(scores, 1 / 12))
    cash = 1 - weights.sum(dim=1)
    torch.testing.assert_close(cash, torch.full_like(cash, 0.5))


def test_weight_is_monotone_and_panels_are_normalized_independently():
    scores = torch.zeros((2, 6), dtype=torch.float64)
    scores[1] = torch.linspace(-0.5, 0.5, 6, dtype=scores.dtype)
    before = focusnet.focus_weights(torch, scores)
    scores[0, 2] = 0.75

    after = focusnet.focus_weights(torch, scores)

    assert after[0, 2] > before[0, 2]
    peers = (0, 1, 3, 4, 5)
    assert torch.all(after[0, peers] < before[0, peers])
    assert after[0].sum() > before[0].sum()
    assert torch.all(before[1, 1:] > before[1, :-1])
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=0)


def test_weights_are_frozen_and_only_calibration_error_drives_gradient():
    output = torch.zeros((2, 8, 12), dtype=torch.float64)
    scores = torch.tensor(
        [
            [-0.30, -0.20, -0.10, 0.10, 0.20, 0.30],
            [0.15, -0.15, -0.20, 0.20, 0.25, -0.25],
        ],
        dtype=output.dtype,
    )
    actual = torch.tensor(
        [
            [0.15, -0.25, 0.05, 0.20, -0.10, 0.10],
            [0.00, 0.15, 0.20, -0.10, 0.35, -0.15],
        ],
        dtype=output.dtype,
    )
    output[:, TARGET_ROWS, 10] = scores
    output[:, TARGET_ROWS, 11] = scores
    y = torch.zeros((2, 8, 6), dtype=output.dtype)
    y[:, TARGET_ROWS, 1] = actual
    output.requires_grad_()
    net = focusnet.selected_payoff(torch, output.reshape(16, 12))

    assert net.requires_grad
    assert not focusnet.focus_weights(torch, net).requires_grad
    objective = focusnet.focus_loss(torch, output.reshape(16, 12), y.reshape(16, 6))
    objective.backward()

    mass = torch.exp(scores / focusnet.TEMPERATURE)
    frozen_weights = mass / (6 + mass.sum(dim=1, keepdim=True))
    error = scores - actual
    expected_loss = (frozen_weights * error.square()).sum(dim=1).mean()
    torch.testing.assert_close(objective, expected_loss)

    # At zero sign and magnitude logits the branch slopes have closed forms.
    slopes = output.new_tensor([math.log(2) / 2, 0.25, -0.25, 0.5, 0.5])
    d_loss_d_score = 2 * frozen_weights * error / len(scores)
    expected_grad = torch.zeros_like(output)
    expected_grad[:, TARGET_ROWS, 7:12] = d_loss_d_score[..., None] * slopes
    torch.testing.assert_close(output.grad, expected_grad)


def test_focus_term_excludes_btc_and_eth_outputs_and_labels():
    output = torch.zeros((2, 8, 12), dtype=torch.float64)
    y = torch.ones((2, 8, 6), dtype=output.dtype)
    modified_output = output.clone()
    modified_y = y.clone()
    modified_output[:, CONTEXT_ROWS, :] = 100.0
    modified_y[:, CONTEXT_ROWS, :] = -100.0

    baseline = focusnet.focus_loss(torch, output.reshape(16, 12), y.reshape(16, 6))
    changed = focusnet.focus_loss(
        torch, modified_output.reshape(16, 12), modified_y.reshape(16, 6)
    )

    torch.testing.assert_close(baseline, output.new_tensor(0.5))
    torch.testing.assert_close(changed, baseline, rtol=0, atol=0)


def test_selected_payoff_matches_single_member_decoded_after_cost_including_clip():
    output = torch.zeros((16, 12), dtype=torch.float64)
    output[:, 7] = torch.linspace(-2.0, 2.0, len(output), dtype=output.dtype)
    output[:, 8] = 0.8
    output[:, 9] = -0.4
    output[:, 10] = 0.15
    output[:, 11] = -0.25
    output[0, 10:12] = 10.0
    output[1, 10:12] = -10.0

    implied_bp = focusnet.selected_payoff(torch, output).numpy() * focusnet.UNIT
    decoded = conditional.decode(output.numpy()[None, ...])
    decoded_net_bp = tide.after_cost(decoded["pred"]).reshape(2, 8)[:, TARGET_ROWS]

    np.testing.assert_allclose(implied_bp, decoded_net_bp, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(implied_bp[0, :2], [1500, -1500])


def test_total_loss_keeps_parent_loss_and_adds_only_weighted_calibration():
    data = torch.linspace(-0.4, 0.4, 16 * 12, dtype=torch.float64)
    output = data.reshape(16, 12).requires_grad_()
    y = torch.from_numpy(conditional.labels(np.linspace(-300, 500, 16)))

    parent_loss = conditional.loss(torch, output, y)
    term = focusnet.focus_loss(torch, output, y)
    combined = focusnet.loss(torch, output, y)

    assert term.item() > 0
    torch.testing.assert_close(combined, parent_loss + focusnet.WEIGHT * term)
    (actual_grad,) = torch.autograd.grad(combined, output)
    (parent_grad,) = torch.autograd.grad(parent_loss, output)
    (term_grad,) = torch.autograd.grad(term, output)
    torch.testing.assert_close(actual_grad, parent_grad + focusnet.WEIGHT * term_grad)


def test_selected_payoff_rejects_incomplete_panel():
    with pytest.raises(ValueError, match="expected complete panels"):
        focusnet.selected_payoff(torch, torch.zeros((7, 12)))


def test_weight_rejects_wrong_number_of_coins():
    with pytest.raises(ValueError, match="invalid six coin scores"):
        focusnet.focus_weights(torch, torch.zeros((2, 5)))


def test_focus_loss_rejects_inconsistent_outcome_shape():
    with pytest.raises(ValueError, match="inconsistent outcomes"):
        focusnet.focus_loss(torch, torch.zeros((8, 12)), torch.zeros((8, 5)))
