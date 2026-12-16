"""Synthetic contract tests for the fixed-calibration spot quality veto."""

import numpy as np
import pytest

from scripts import spot_quality_policy as policy

TRADE_ASSETS = [0, 1, 3, 5, 6, 7]
CONTEXT_ASSETS = [2, 4]


def test_veto_only_removes_a_parent_entry_and_preserves_surviving_exposure():
    flags = np.zeros((4, 8), dtype=bool)
    flags[[0, 1, 3], [1, 5, 7]] = True
    votes = np.zeros_like(flags, dtype=int)
    votes[[0, 1, 3], [1, 5, 7]] = [2, 1, 3]

    result = policy.apply(flags, votes.ravel())

    expected = np.zeros_like(flags)
    expected[1, 5] = True
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("scores", "own_edge", "expected_votes"),
    [
        ([-4, -5, -2], [-1, -1, -1], 2),
        ([-4, -5, -2], [-1, 1, -1], 1),
        ([-4, -3, -2], [-1, -1, -1], 1),
        ([-4, -5, -6], [-1, 0, 0], 1),
        ([-4, -5, -6], [-1, -1, -1], 3),
    ],
)
def test_votes_require_both_strict_conditions_in_each_member(
    scores, own_edge, expected_votes
):
    cutoffs = policy.calibrate(np.full((3, 100, 8), -3.0))
    values = np.broadcast_to(np.asarray(scores)[:, None, None], (3, 1, 8)).copy()
    values[:, 0, 0] = own_edge
    fields = policy.decision_fields(values, cutoffs)

    assert fields["quality_votes"][0] == expected_votes
    flags = np.zeros((1, 8), dtype=bool)
    flags[0, 0] = True
    assert bool(policy.apply(flags, fields["quality_votes"])[0, 0]) == (
        expected_votes < 2
    )


def test_market_and_training_basket_exclude_btc_eth_and_basket_trims_both_tails():
    gross = np.zeros((2, 8))
    gross[:, TRADE_ASSETS] = [[-100, -4, 0, 2, 10, 1000], [-20, 1, 1, 3, 7, 9]]
    gross[:, CONTEXT_ASSETS] = [[-9000, -8000], [8000, 9000]]
    context_reversed = gross.copy()
    context_reversed[:, CONTEXT_ASSETS] *= -1
    values = np.broadcast_to(gross, (3, 2, 8))
    changed = np.broadcast_to(context_reversed, values.shape)
    expected_market = np.tile([1.0, 2.0], (3, 1))
    np.testing.assert_array_equal(policy.market(values), expected_market)
    np.testing.assert_array_equal(policy.market(changed), expected_market)

    # The central four eligible returns average 2 and 3 respectively.
    expected = 0.5 * gross[:, TRADE_ASSETS] + np.array([[1.0], [1.5]])
    for panel in (gross, context_reversed):
        labels = policy.objective(panel.ravel()).reshape(panel.shape)
        np.testing.assert_array_equal(labels[:, TRADE_ASSETS], expected)

    wider_tails = gross.copy()
    wider_tails[:, TRADE_ASSETS[0]] -= 1000
    wider_tails[:, TRADE_ASSETS[-1]] += 1000
    central_assets = TRADE_ASSETS[1:-1]
    np.testing.assert_array_equal(
        policy.objective(wider_tails.ravel()).reshape(gross.shape)[:, central_assets],
        expected[:, 1:-1],
    )


def test_fixed_cutoffs_and_decisions_have_a_time_local_prefix():
    calibration = np.broadcast_to(
        np.stack([np.arange(-100, 0), np.arange(100), np.arange(-200, -100)])[
            :, :, None
        ],
        (3, 100, 8),
    )
    cutoffs = policy.calibrate(calibration)
    np.testing.assert_array_equal(cutoffs, [-75.25, 0.0, -175.25])
    prefix = np.broadcast_to(
        np.array([[-76, -75], [-1, 0], [-176, -175]])[:, :, None], (3, 2, 8)
    )
    flags = np.zeros((2, 8), dtype=bool)
    flags[:, 0] = True
    prefix_fields = policy.decision_fields(prefix, cutoffs)
    np.testing.assert_array_equal(
        prefix_fields["quality_votes"].reshape(2, 8)[:, 0], [3, 0]
    )
    prefix_flags = policy.apply(flags, prefix_fields["quality_votes"])
    np.testing.assert_array_equal(prefix_flags[:, 0], [False, True])

    for future_edge in (-1000.0, 1000.0):
        future = np.full((3, 120, 8), future_edge)
        extended = policy.decision_fields(
            np.concatenate((prefix, future), axis=1), cutoffs
        )
        for key, expected in prefix_fields.items():
            np.testing.assert_array_equal(extended[key][: flags.size], expected)
        extended_flags = np.pad(flags, ((0, future.shape[1]), (0, 0)))
        np.testing.assert_array_equal(
            policy.apply(extended_flags, extended["quality_votes"])[: len(flags)],
            prefix_flags,
        )


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((2, 4, 8)),
        np.zeros((3, 0, 8)),
        np.zeros((3, 4, 7)),
        np.full((3, 4, 8), np.nan),
        np.full((3, 4, 8), np.inf),
        np.full((3, 4, 8), "0"),
    ],
)
def test_market_rejects_malformed_or_nonfinite_scores(values):
    with pytest.raises(ValueError, match="bad ensemble scores"):
        policy.market(values)


@pytest.mark.parametrize(
    "gross",
    [np.zeros(7), np.zeros((1, 8)), np.full(8, np.nan), np.full(8, -10_000)],
)
def test_objective_rejects_malformed_or_nonfinite_labels(gross):
    with pytest.raises(ValueError, match="bad return labels"):
        policy.objective(gross)


@pytest.mark.parametrize(
    "cutoffs", [[-1, -2], [-1, np.nan, -2], [-1, np.inf, -2], [-1, 1, -2], ["0"] * 3]
)
def test_vote_calculation_rejects_unsealed_cutoffs(cutoffs):
    with pytest.raises(ValueError, match="unsealed cutoffs"):
        policy.decision_fields(np.zeros((3, 1, 8)), cutoffs)


def test_calibration_requires_at_least_100_observations():
    with pytest.raises(ValueError, match="small calibration panel"):
        policy.calibrate(np.zeros((3, 99, 8)))


@pytest.mark.parametrize(
    ("flags", "votes"),
    [
        (np.zeros((1, 7), dtype=bool), np.zeros(7, dtype=int)),
        (np.zeros((1, 8), dtype=int), np.zeros(8, dtype=int)),
        (np.ones((1, 8), dtype=bool), np.zeros(8, dtype=int)),
        (np.array([[False, False, True, False, False, False, False, False]]), [0] * 8),
        (np.zeros((1, 8), dtype=bool), np.zeros((1, 8), dtype=int)),
        (np.zeros((1, 8), dtype=bool), [np.nan] * 8),
        (np.zeros((1, 8), dtype=bool), [-1] * 8),
        (np.zeros((1, 8), dtype=bool), [4] * 8),
    ],
)
def test_apply_rejects_invalid_parent_exposure_or_votes(flags, votes):
    with pytest.raises(ValueError, match="bad veto inputs"):
        policy.apply(flags, votes)
