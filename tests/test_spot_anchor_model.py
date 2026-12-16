"""Synthetic regression checks for the 12-hour spot anchor forecaster."""

import numpy as np
import pytest

from scripts import spot_anchor_model as model
from scripts import spot_swing_data as data
from scripts import spot_swing_model as swing

INVESTIBLE = np.array([True, True, False, True, False, True, True, True])


def test_price_target_uses_fixed_250bp_units_and_preserves_other_labels():
    returns = np.array([-500.0, -250.0, 0.0, 250.0, 500.0, 125.0, -125.0, 750.0])
    adverse = np.maximum(-returns, 0)
    scale = np.arange(80.0, 160.0, 10.0)
    drop = adverse >= 50
    regime = np.full(8, 2)

    targets = model.labels(returns, adverse, scale, drop, regime)

    np.testing.assert_array_equal(targets[:, 0], [-2, -1, 0, 1, 2, 0.5, -0.5, 3])
    np.testing.assert_array_equal(
        targets[:, 1:], swing.labels(returns, adverse, scale, drop, regime)[:, 1:]
    )


def test_price_target_requires_the_completed_12_hour_path():
    bars = np.full((722, 8), 100.0)
    bars[0] = 1.0
    bars[721] = 102.5
    with pytest.raises(ValueError, match="incomplete 12h label"):
        data.labels(bars[:-1], [0])

    returns, adverse, drop, regime = data.labels(bars, [0])
    targets = model.labels(returns, adverse, np.ones(8), drop, regime)
    np.testing.assert_array_equal(targets[:, 0], np.ones(8))


def test_decode_reconstructs_bp_and_averages_member_probabilities():
    outputs = np.zeros((2, 16, 10))
    scale = np.arange(80.0, 96.0)
    relative = np.array([-0.75, -0.5, 8, -0.25, -4, 0.25, 0.5, 0.75])
    outputs[:, :, 0] = np.repeat([[0.5, -2.0], [1.5, 0.0]], 8, axis=1)
    outputs[:, :, 1] = np.tile(relative, 2)
    outputs[0, :, 2:7] = np.log([1 / 3, 1 / 4, 1 / 3, 3, 1])
    outputs[1, :, 2:7] = np.log([3, 3 / 2, 3, 1 / 3, 3])
    outputs[0, :, 7:10] = 1_000 + np.log([1, 2, 1])
    outputs[1, :, 7:10] = -1_000 + np.log([3, 1, 4])

    decoded = model.decode(outputs, scale)

    common = np.repeat([250.0, -250.0], 8)
    alpha = np.tile(relative, 2) * 250
    np.testing.assert_array_equal(decoded["common"], common)
    np.testing.assert_array_equal(decoded["alpha"], alpha)
    np.testing.assert_array_equal(decoded["pred"], common + alpha)
    np.testing.assert_array_equal(decoded["sd"], np.repeat([125.0, 250.0], 8))
    np.testing.assert_array_equal(
        decoded["alpha"].reshape(2, 8)[:, INVESTIBLE].mean(1), [0, 0]
    )
    np.testing.assert_allclose(decoded["up"], 0.5)
    np.testing.assert_allclose(decoded["win"], 0.4)
    np.testing.assert_allclose(decoded["loss"], 0.5)
    np.testing.assert_allclose(decoded["extreme"], 3 / 16)
    np.testing.assert_allclose(decoded["excess"], np.log(8) * scale / 2)
    states = np.column_stack([decoded[key] for key in ("bear", "neutral", "bull")])
    np.testing.assert_allclose(states, np.tile([5 / 16, 5 / 16, 3 / 8], (16, 1)))


@pytest.mark.parametrize("slot,column", [(2, 0), (5, 1), (4, 9)])
def test_decode_rejects_inconsistent_common_forecasts_and_uncentered_spreads(
    slot, column
):
    outputs = np.zeros((2, 16, 10))
    outputs[1, 8 + slot, column] = 0.125

    with pytest.raises(ValueError, match="invalid common or relative forecast"):
        model.decode(outputs, np.ones(16))


def test_decode_rejects_spread_centered_over_all_eight_instead_of_investible_six():
    outputs = np.zeros((1, 8, 10))
    outputs[0, [0, 2], 1] = [1.0, -1.0]

    with pytest.raises(ValueError, match="invalid common or relative forecast"):
        model.decode(outputs, np.ones(8))


@pytest.mark.parametrize("direction", [-1, 1])
def test_calibration_keeps_risk_corrections_and_discards_signed_price_bias(direction):
    scale = np.repeat([50.0, 150.0, 250.0], 8) * np.sqrt(3)
    raw = {
        "pred": np.linspace(-175.0, 200.0, 24),
        "loss": np.full(24, 0.4),
        "extreme": np.full(24, 0.1),
    }
    returns = raw["pred"] + direction * 1_000
    adverse = np.full(24, 350.0)
    drop = np.ones(24, dtype=bool)
    context = ~np.tile(INVESTIBLE, 3)
    returns[context] = -direction * 100_000
    adverse[context] = 0
    drop[context] = False
    rows = (None, scale, returns, adverse, drop, None, None)

    baseline = swing.calibrate(raw, rows)
    assert all(direction * group["residual"] > 0 for group in baseline)
    groups = model.calibrate(raw, rows)
    assert [group["n"] for group in groups] == [6, 6, 6]
    assert [group["residual"] for group in groups] == [0.0, 0.0, 0.0]
    drop_offset = 6 * 0.6 / 262
    tail_offset = 6 * 0.9 / 262
    np.testing.assert_allclose([group["drop"] for group in groups], drop_offset)
    np.testing.assert_allclose([group["tail"] for group in groups], tail_offset)

    adjusted = model.adjust(raw, scale, groups)
    np.testing.assert_array_equal(adjusted["pred"], raw["pred"])
    np.testing.assert_allclose(adjusted["loss"], 0.4 + drop_offset)
    np.testing.assert_allclose(adjusted["extreme"], 0.1 + tail_offset)
    groups[1]["residual"] = direction * 0.01
    with pytest.raises(ValueError, match="return uplift not permitted"):
        model.adjust(raw, scale, groups)


@pytest.fixture
def ranking_inputs():
    prior = dict.fromkeys(
        (
            "fresh_extreme",
            "payoff_extreme",
            "tail_extreme",
            "role_mixed",
            "tail_loss",
            "tail_excess",
            "swing_loss",
            "swing_excess",
            "swing_extreme",
        )
    )
    prior = {key: np.zeros(8) for key in prior}
    prior["eligible"] = INVESTIBLE.copy()
    prior["role_unfamiliar"] = np.zeros(8, dtype=bool)
    raw = {
        "pred": np.array([300.0, 200.0, 5_000.0, 0.0, 5_000.0, 0.0, 0.0, 0.0]),
        "loss": np.zeros(8),
        "excess": np.zeros(8),
        "extreme": np.zeros(8),
    }
    return prior, raw


def test_rank_excludes_btc_and_eth_even_with_the_highest_returns(ranking_inputs):
    prior, raw = ranking_inputs
    flag, _, _ = model.rank(prior, raw)
    assert np.flatnonzero(flag).tolist() == [0]

    prior["eligible"][[2, 4]] = True
    with pytest.raises(ValueError, match="malformed context eligibility"):
        model.rank(prior, raw)


@pytest.mark.parametrize(
    "key",
    [
        "fresh_extreme",
        "payoff_extreme",
        "tail_extreme",
        "role_mixed",
        "swing_extreme",
        "extreme",
    ],
)
def test_each_probability_veto_uses_strict_quarter_cutoff(key, ranking_inputs):
    prior, raw = ranking_inputs
    risk = (raw if key == "extreme" else prior)[key]
    risk[0] = np.nextafter(0.25, 0.0)
    flag, _, _ = model.rank(prior, raw)
    assert np.flatnonzero(flag).tolist() == [0]

    risk[0] = 0.25
    flag, _, _ = model.rank(prior, raw)
    assert np.flatnonzero(flag).tolist() == [1]


def test_unfamiliar_role_veto_blocks_preferred_candidate(ranking_inputs):
    prior, raw = ranking_inputs
    prior["role_unfamiliar"][0] = True

    flag, _, _ = model.rank(prior, raw)

    assert np.flatnonzero(flag).tolist() == [1]


def test_rank_reserves_maximum_risk_per_component_without_mutating_inputs(
    ranking_inputs,
):
    prior, raw = ranking_inputs
    raw["loss"][:3] = [0.8, 0.2, 0.3]
    prior["swing_loss"][:3] = [0.3, 0.6, 0.4]
    prior["tail_loss"][:3] = [0.2, 0.5, 0.9]
    raw["excess"][:3] = [30, 10, 20]
    prior["swing_excess"][:3] = [50, 20, 10]
    prior["tail_excess"][:3] = [10, 40, 15]
    snapshots = [
        {key: value.copy() for key, value in group.items()} for group in (prior, raw)
    ]

    _, net, margin = model.rank(prior, raw)

    expected_reserve = np.r_[
        12.5 * np.array([0.8, 0.6, 0.9]) + 0.05 * np.array([50, 40, 20]), np.zeros(5)
    ]
    np.testing.assert_allclose(net - margin, expected_reserve)
    for group, snapshot in zip((prior, raw), snapshots, strict=True):
        for key, value in snapshot.items():
            np.testing.assert_array_equal(group[key], value)


@pytest.mark.parametrize(
    "field", ["truth", "drop", "timestamp", "observed_adverse", "environment"]
)
def test_rank_rejects_premature_outcome_fields(field, ranking_inputs):
    prior, raw = ranking_inputs
    prior[field] = np.zeros(8)

    with pytest.raises(ValueError, match="premature labels"):
        model.rank(prior, raw)
