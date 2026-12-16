"""Deterministic CPU checks for the conditional spot model."""

import numpy as np
import pytest
import torch

from scripts import spot_conditional_model as conditional
from scripts import spot_factor_model as factor
from scripts import spot_tide_model as tide

TARGET_ROWS = (0, 1, 3, 5, 6, 7)


def test_decode_weights_signed_magnitudes_and_both_asset_residuals():
    forecasts = np.zeros((1, 8, 12))
    forecasts[..., 7] = np.log(3.0)
    forecasts[..., 8:10] = np.log(np.expm1([1.2, 0.8]))
    up_residual = np.linspace(-0.3, 0.3, 8)
    down_residual = np.linspace(0.5, -0.2, 8)
    forecasts[0, :, 10] = up_residual
    forecasts[0, :, 11] = down_residual

    decoded = conditional.decode(forecasts)

    np.testing.assert_allclose(decoded["market_up"], np.full(8, 0.75))
    expected_net_bp = 250.0 * (
        0.75 * (1.2 + up_residual) + 0.25 * (-0.8 + down_residual)
    )
    np.testing.assert_allclose(tide.after_cost(decoded["pred"]), expected_net_bp)


def test_ensemble_mixes_scenarios_within_each_member_before_averaging():
    forecasts = np.zeros((2, 8, 12))
    forecasts[:, :, 7] = np.log([4.0, 0.25])[:, None]
    forecasts[:, :, 8:10] = np.log(np.expm1([[2.2, 0.3], [0.2, 1.1]]))[:, None, :]

    decoded = conditional.decode(forecasts)

    # These members predict 1.70 and -0.84 units. Mixing independent means gives 0.25.
    np.testing.assert_allclose(decoded["market_up"], np.full(8, 0.5))
    np.testing.assert_allclose(tide.after_cost(decoded["pred"]), np.full(8, 107.5))


def test_network_centers_each_residual_on_six_targets_per_panel():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = conditional.network(torch).double()
    raw = torch.tensor(
        [
            [[1, 5], [2, 4], [90, 80], [3, 3], [100, 70], [4, 2], [5, 1], [6, 0]],
            [[6, 4], [5, 0], [80, 90], [4, 8], [70, 100], [3, 2], [2, 6], [1, 4]],
        ],
        dtype=torch.float64,
    )
    features = torch.zeros((16, conditional.WIDTH), dtype=torch.float64)

    handle = model.relative.register_forward_hook(lambda *_: raw)
    try:
        with torch.no_grad():
            residual = model(features).reshape(2, 8, 12)[..., 10:12]
    finally:
        handle.remove()

    expected_center = torch.tensor([[3.5, 2.5], [3.5, 4.0]], dtype=raw.dtype)
    torch.testing.assert_close(residual, raw - expected_center[:, None, :])
    torch.testing.assert_close(
        residual[:, TARGET_ROWS].mean(dim=1), torch.zeros_like(expected_center)
    )


def test_label_regime_routes_only_matching_magnitude_and_residual_gradients():
    labels = torch.zeros((2, 8, 6), dtype=torch.float64)
    common = torch.tensor([1.0, -1.0], dtype=labels.dtype)
    deviations = torch.tensor([-0.5, -0.4, -0.3, 0.3, 0.4, 0.5], dtype=labels.dtype)
    labels[:, (2, 4), 1] = -8.0 * common[:, None]
    labels[:, TARGET_ROWS, 1] = common[:, None] + deviations
    labels[..., 0] = labels[..., 1] > 0
    labels = labels.reshape(16, 6)
    shared, relative = factor.components(torch, labels)
    torch.testing.assert_close(shared[:, 0], common)
    torch.testing.assert_close(relative, deviations.expand(2, -1))

    output = torch.zeros((16, 12), dtype=labels.dtype, requires_grad=True)
    conditional.loss(torch, output, labels).backward()
    grad = output.grad.reshape(2, 8, 12)

    assert grad[0, 0, 7] < 0 < grad[1, 0, 7]
    assert grad[0, 0, 8] != 0 and grad[0, 0, 9] == 0
    assert grad[1, 0, 9] != 0 and grad[1, 0, 8] == 0
    assert torch.count_nonzero(grad[0, TARGET_ROWS, 10]).item() == 6
    assert torch.count_nonzero(grad[1, TARGET_ROWS, 11]).item() == 6
    assert torch.count_nonzero(grad[0, :, 11]).item() == 0
    assert torch.count_nonzero(grad[1, :, 10]).item() == 0
    assert torch.count_nonzero(grad[:, (2, 4), 7:]).item() == 0


@pytest.mark.parametrize(
    "forecasts",
    [np.zeros((1, 7, 12)), np.full((1, 8, 12), np.nan), np.full((1, 8, 12), np.inf)],
    ids=["incomplete-grid", "nan", "infinity"],
)
def test_decode_rejects_invalid_forecast_input(forecasts):
    with pytest.raises(ValueError, match="invalid conditional forecasts"):
        conditional.decode(forecasts)


def test_return_conversion_accounts_for_round_trip_cost_once():
    forecasts = np.zeros((1, 8, 12))
    forecasts[..., 10] = 0.4
    forecasts[..., 11] = 0.4
    gross_bp = conditional.decode(forecasts)["pred"]

    expected_net_bp = 100.0
    cost_ratio = ((1.0 - tide.FEE) * (1.0 - tide.SLIP)) / (
        (1.0 + tide.FEE) * (1.0 + tide.SLIP)
    )
    expected_gross_bp = (10000.0 + expected_net_bp) / cost_ratio - 10000.0
    np.testing.assert_allclose(gross_bp, np.full(8, expected_gross_bp))
    np.testing.assert_allclose(
        conditional.labels(gross_bp)[:, 1] * 250.0, np.full(8, expected_net_bp)
    )
