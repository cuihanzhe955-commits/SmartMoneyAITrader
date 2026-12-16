import numpy as np
import pytest

from scripts import spot_payoff_model as model
from scripts.spot_netprofit_train import SLIP, after_cost


def selection_inputs(groups=1):
    return {
        "eligible": np.tile([True, True, False, True, False, True, True, True], groups),
        "pred": np.full(8 * groups, 100.0),
        "dip": np.zeros(8 * groups),
        "excess": np.zeros(8 * groups),
        "extreme": np.zeros(8 * groups),
        "prior_extreme": np.zeros(8 * groups),
        "prior_mixed": np.zeros(8 * groups),
        "unfamiliar": np.zeros(8 * groups, dtype=bool),
    }


def test_select_uses_cost_and_risk_adjusted_margin_per_basket():
    inputs = selection_inputs(3)
    inputs["pred"][:8] = [100, 100, 1000, 111, 1000, 103, 70, 70]
    inputs["dip"][3] = 1.0
    inputs["excess"][5] = 100.0
    inputs["pred"][8:16] = [70, 120, 1000, 70, 1000, 70, 70, 70]
    inputs["pred"][16:] = -20.0
    original = {name: values.copy() for name, values in inputs.items()}

    flag, net, margin = model.select(**inputs)

    expected = np.zeros(24, dtype=bool)
    expected[[0, 9]] = True
    assert flag.dtype == np.dtype(bool)
    np.testing.assert_array_equal(flag, expected)
    np.testing.assert_allclose(net, after_cost(original["pred"], SLIP))
    np.testing.assert_allclose(
        margin, net - 12.5 * original["dip"] - 0.05 * original["excess"]
    )
    for name, values in inputs.items():
        np.testing.assert_array_equal(values, original[name])


def test_select_blocks_each_risk_at_the_boundary():
    inputs = selection_inputs()
    inputs["pred"][:] = [301, 302, 1000, 303, 1000, 304, 110, 120]
    inputs["extreme"][0] = 0.25
    inputs["prior_extreme"][1] = 0.25
    inputs["prior_mixed"][3] = 0.25
    inputs["unfamiliar"][5] = True
    for key in ("extreme", "prior_extreme", "prior_mixed"):
        inputs[key][7] = np.nextafter(0.25, 0.0)

    flag, _, _ = model.select(**inputs)

    np.testing.assert_array_equal(np.flatnonzero(flag), [7])


def test_select_requires_strictly_positive_margin():
    inputs = selection_inputs()
    inputs["pred"][:] = 0.0
    inputs["pred"][0] = 100.0
    net_at_100 = after_cost(inputs["pred"], SLIP)[0]
    inputs["excess"][0] = net_at_100 / 0.05
    assert net_at_100 == 0.05 * inputs["excess"][0]

    flag, _, margin = model.select(**inputs)

    assert margin[0] == 0.0
    assert not flag.any()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("eligible", np.ones(8, dtype=int)),
        ("eligible", np.ones(8, dtype=bool)),
        ("unfamiliar", np.zeros(8, dtype=float)),
        ("pred", np.zeros((8, 1))),
        ("pred", np.zeros(16)),
        ("pred", np.full(8, np.nan)),
        ("dip", np.full(8, -0.01)),
        ("excess", np.full(8, -0.01)),
        ("extreme", np.full(8, 1.01)),
        ("prior_extreme", np.full(8, np.inf)),
        ("prior_mixed", np.full(8, -0.01)),
    ],
)
def test_select_rejects_invalid_inputs(name, value):
    inputs = selection_inputs()
    inputs[name] = value

    with pytest.raises(ValueError):
        model.select(**inputs)


@pytest.mark.parametrize("length", [0, 7, 9])
def test_select_rejects_incomplete_baskets(length):
    inputs = {name: values[:length] for name, values in selection_inputs(2).items()}

    with pytest.raises(ValueError):
        model.select(**inputs)


def test_decode_applies_nonlinear_transforms_before_ensemble_aggregation():
    outputs = [
        np.array([[2, 1, 2, -1, 2, 0, 1], [-1, 1, 4, 0, 1, -2, 2]], dtype=float),
        np.array([[-2, -1, 0, 2, -2, 3, 0], [-3, 2, 1, 4, -1, 0, -2]], dtype=float),
    ]
    scale = np.array([20.0, 40.0])
    members = np.stack(outputs)
    probabilities = 1 / (1 + np.exp(-members))
    magnitudes = np.logaddexp(0, members)
    up = probabilities[:, :, 0]
    loss = probabilities[:, :, 3]
    prediction = (up * magnitudes[:, :, 1] - (1 - up) * magnitudes[:, :, 2]) * scale
    expected = {
        "up": up.mean(axis=0),
        "pred": prediction.mean(axis=0),
        "sd": prediction.std(axis=0),
        "loss": loss.mean(axis=0),
        "extreme": (loss * probabilities[:, :, 4]).mean(axis=0),
        "excess": (magnitudes[:, :, 5] * scale).mean(axis=0),
        "win": probabilities[:, :, 6].mean(axis=0),
    }

    actual = model.decode(outputs, scale)

    for key, values in expected.items():
        np.testing.assert_allclose(actual[key], values, rtol=1e-6)
    assert actual["pred"][1] < 0
    np.testing.assert_array_equal(outputs, members)
    np.testing.assert_array_equal(scale, [20.0, 40.0])


def test_decode_remains_finite_for_large_finite_logits():
    logits = np.array([[1000, 1000, -1000, -1000, 1000, 1000, -1000]], dtype=float)

    actual = model.decode([logits, -logits], np.array([20.0]))

    for values in actual.values():
        assert np.all(np.isfinite(values))
    np.testing.assert_allclose(actual["pred"], [0.0])
    np.testing.assert_allclose(actual["sd"], [20000.0])


@pytest.mark.parametrize(
    ("outputs", "scale"),
    [
        ([], np.ones(1)),
        ([np.zeros((0, 7))], np.ones(0)),
        ([np.zeros((1, 6))], np.ones(1)),
        ([np.zeros((1, 7)), np.zeros((2, 7))], np.ones(1)),
        ([np.zeros((1, 7))], np.ones((1, 1))),
        ([np.zeros((1, 7))], np.ones(2)),
        ([np.zeros((1, 7))], np.zeros(1)),
        ([np.zeros((1, 7))], -np.ones(1)),
        ([np.zeros((1, 7))], np.array([np.inf])),
        ([np.full((1, 7), np.nan)], np.ones(1)),
        ([np.full((1, 7), np.inf)], np.ones(1)),
    ],
)
def test_decode_rejects_invalid_inputs(outputs, scale):
    with pytest.raises(ValueError):
        model.decode(outputs, scale)
