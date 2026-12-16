"""CPU checks for the shared market move and per-asset return model."""

import numpy as np
import pytest
import torch

from scripts import spot_choice_model as choice
from scripts import spot_factor_model as factor
from scripts import spot_tide_model as tide

_WIDTH = 208
_TARGETS = [0, 1, 3, 5, 6, 7]
_CONTEXT = [2, 4]


@pytest.fixture
def model_and_input():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1559)
        model = factor.network(torch)
        inputs = torch.randn(3 * 8, _WIDTH) * 0.25
    return model.cpu().eval(), inputs


def test_factor_repeats_the_shared_forecast_and_centers_only_tradable_assets(
    model_and_input,
):
    model, inputs = model_and_input
    contexts_changed = inputs.reshape(-1, 8, _WIDTH).clone()
    contexts_changed[:, 2] += 2.0
    contexts_changed[:, 4] -= 1.0
    with torch.no_grad():
        forecasts = model(contexts_changed.reshape(-1, _WIDTH)).reshape(-1, 8, 9)
    shared = forecasts[..., 7]
    residual = forecasts[:, _TARGETS, 8]
    torch.testing.assert_close(shared, shared[:, :1].expand_as(shared))
    torch.testing.assert_close(
        residual.mean(dim=1), torch.zeros(len(residual)), rtol=0, atol=1e-6
    )
    assert torch.count_nonzero(residual.abs() > 1e-6).item() > 0


def test_simultaneous_target_permutations_are_equivariant(model_and_input):
    model, inputs = model_and_input
    # Keep the two context rows fixed and change the target order within each time.
    order = [7, 5, 2, 1, 4, 6, 0, 3]
    assert all(order[index] == index for index in _CONTEXT)
    arranged = inputs.reshape(-1, 8, _WIDTH)
    with torch.no_grad():
        original = model(inputs).reshape(-1, 8, 9)
        permuted = model(arranged[:, order].reshape(-1, _WIDTH)).reshape(-1, 8, 9)
    torch.testing.assert_close(permuted, original[:, order], rtol=1e-5, atol=2e-6)


def test_forecasts_are_independent_between_timestamps(model_and_input):
    model, inputs = model_and_input
    changed = inputs.clone()
    changed[8:16] = changed[8:16].flip(dims=[1]) + 2
    with torch.no_grad():
        batched = model(inputs)
        standalone = torch.cat([model(group) for group in inputs.split(8)])
        modified = model(changed)
        reordered = model(torch.cat([inputs[16:], inputs[:16]]))
    torch.testing.assert_close(batched, standalone, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(batched[:8], modified[:8])
    torch.testing.assert_close(batched[16:], modified[16:])
    assert not torch.allclose(batched[8:16], modified[8:16])
    torch.testing.assert_close(reordered, torch.cat([batched[16:], batched[:16]]))


def test_decode_uses_basis_points_clips_each_member_and_converts_costs_once():
    first = np.zeros((8, 9), dtype=np.float64)
    other = np.zeros_like(first)
    first[:, 7] = 1.0
    first[:, 8] = [-20.0, -1.0, 0.0, 0.25, 0.0, 20.0, -0.5, 2.0]
    other[:, 7] = -0.25
    other[:, 8] = [0.5, 1.0, 0.0, -20.0, 0.0, -0.25, 20.0, -2.0]
    first[:, 0] = 1.75
    other[:, 4] = 0.33
    decoded = factor.decode([first, other])
    baseline = choice.decode([first[:, :7], other[:, :7]])
    expected_net = np.array(
        [
            [-1500.0, 0.0, 250.0, 312.5, 250.0, 1500.0, 125.0, 750.0],
            [62.5, 187.5, -62.5, -1500.0, -62.5, -125.0, 1500.0, -562.5],
        ]
    )
    assert decoded.keys() == baseline.keys()
    np.testing.assert_allclose(decoded["pred"], tide.before_cost(expected_net).mean(0))
    for key in baseline.keys() - {"pred"}:
        np.testing.assert_allclose(decoded[key], baseline[key])


def test_labels_retain_the_existing_cost_aware_targets():
    gross = np.linspace(-275.0, 425.0, 16)
    labels = factor.labels(gross)
    assert labels.shape == (16, 6)
    np.testing.assert_allclose(labels, choice.labels(gross))
    np.testing.assert_allclose(labels[:, 1], tide.after_cost(gross) / 250.0)


@pytest.mark.parametrize("shape", [(0, 208), (7, 208), (9, 208), (8, 207), (1, 8, 208)])
def test_network_rejects_malformed_groups(model_and_input, shape):
    model, _ = model_and_input
    with pytest.raises(ValueError):
        model(torch.zeros(shape))


@pytest.mark.parametrize(
    "outputs",
    [
        [],
        [np.zeros((0, 9))],
        [np.zeros((7, 9))],
        [np.zeros((8, 7))],
        [np.zeros((8, 9)), np.zeros((16, 9))],
        [np.full((8, 9), np.nan)],
    ],
)
def test_decode_rejects_invalid_members(outputs):
    with pytest.raises(ValueError):
        factor.decode(outputs)


@pytest.mark.parametrize(
    ("output", "labels"),
    [((8, 7), (8, 6)), ((8, 9), (8, 5)), ((7, 9), (7, 6)), ((8, 9), (16, 6))],
)
def test_loss_rejects_invalid_groups(output, labels):
    with pytest.raises(ValueError):
        factor.loss(torch, torch.zeros(output), torch.zeros(labels))


def test_loss_has_finite_gradients_through_both_factor_outputs(model_and_input):
    model, inputs = model_and_input
    gross = np.array(
        [
            -600,
            -185,
            0,
            220,
            0,
            580,
            -120,
            75,
            400,
            320,
            0,
            500,
            0,
            220,
            150,
            260,
            -500,
            -220,
            0,
            -390,
            0,
            -490,
            -160,
            -250,
        ]
    )
    labels = torch.from_numpy(factor.labels(gross))
    output = model(inputs.requires_grad_())
    output.retain_grad()
    loss = factor.loss(torch, output, labels)
    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
    loss.backward()
    assert torch.isfinite(output.grad).all()
    assert torch.count_nonzero(output.grad[:, 7]).item()
    assert torch.count_nonzero(output.grad[:, 8]).item()
    assert torch.isfinite(inputs.grad).all()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient).item() for gradient in gradients)
