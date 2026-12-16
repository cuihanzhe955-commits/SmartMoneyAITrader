"""Synthetic contract coverage for the closed-forecast adaptation policy."""

import numpy as np
import pytest

from scripts import spot_adapt_policy as policy
from scripts import spot_quality_policy as fixed
from scripts import spot_tide_model as cost

STEP = 4 * 3_600_000
CONTEXT = [2, 4]


def clock(rows):
    return np.arange(rows, dtype=np.int64) * STEP


def test_objective_applies_one_round_trip_before_scaling_and_clipping():
    gross = np.array([0, 0, 200, 200, -2000, 2000, -100, 75], dtype=float)
    scale = np.array([100, 200, 100, 200, 10, 10, 50, 50], dtype=float)
    ratio = (1 - cost.SLIP) * (1 - cost.FEE) / ((1 + cost.SLIP) * (1 + cost.FEE))
    net = (10_000 + gross) * ratio - 10_000
    expected = np.clip(net / scale, -5, 5)

    encoded = policy.objective(gross, scale)
    labels = cost.labels(encoded)
    np.testing.assert_allclose(labels[:, 1], expected, atol=1e-7)
    np.testing.assert_array_equal(labels[:, 0], net > 0)
    np.testing.assert_array_equal(labels[4:6, 1], [-5, 5])
    assert labels[0, 1] == 2 * labels[1, 1]
    assert labels[2, 1] == 2 * labels[3, 1]


@pytest.mark.parametrize(
    ("gross", "scale"),
    [
        ([], []),
        ([0] * 7, [1] * 7),
        (np.zeros((1, 8)), np.ones((1, 8))),
        ([0] * 8, [1] * 7),
        ([-10_000] * 8, [1] * 8),
        ([np.inf] * 8, [1] * 8),
        (["0"] * 8, [1] * 8),
        ([0] * 8, [0] * 8),
        ([0] * 8, [-1] * 8),
        ([0] * 8, [np.nan] * 8),
        ([0] * 8, ["1"] * 8),
    ],
)
def test_objective_rejects_invalid_gross_returns_or_scale(gross, scale):
    with pytest.raises(ValueError, match="invalid normalized target"):
        policy.objective(gross, scale)


def test_threshold_excludes_current_row_and_has_no_future_dependency():
    scores = np.full((3, 43, 8), -1.0)
    scores[:, :10] = -3
    scores[:, 10] = -2
    scores[:, 41] = -4
    scores[:, 42] = -2
    # Keep ten observations below -2. Including row 42 in its own
    # history would then move the 25th percentile to -2.
    scores[:, 0] = -1
    times = clock(43)

    prior_votes, prior_counts = policy.rolling(times, scores, relative=False)
    np.testing.assert_array_equal(prior_counts, np.arange(43))
    assert not prior_votes[:42].any()
    assert prior_votes[42, 0] == 3

    for relative in (False, True):
        expected_votes, expected_counts = policy.rolling(
            times, scores, relative=relative
        )
        future = np.tile(np.linspace(-1000, 1000, 8), (3, 70, 1))
        for tail in (future, -future):
            extended = np.concatenate((scores, tail), axis=1)
            votes, counts = policy.rolling(clock(113), extended, relative=relative)
            np.testing.assert_array_equal(votes[: len(times)], expected_votes)
            np.testing.assert_array_equal(counts[: len(times)], expected_counts)


def test_rolling_window_includes_left_boundary_and_drops_older_forecasts():
    window_rows = 28 * 6
    times = clock(window_rows + 2)
    scores = np.full((3, len(times), 8), -1.0)
    scores[:, :42] = -100
    scores[:, -2:] = -2

    votes, counts = policy.rolling(times, scores, relative=False)
    np.testing.assert_array_equal(
        counts[-3:], [window_rows - 1, window_rows, window_rows]
    )
    np.testing.assert_array_equal(votes[-2:, 0], [0, 3])


def test_veto_requires_same_member_agreement_and_skips_btc_eth():
    scores = np.full((3, 44, 8), -2.0)
    scores[:, 42] = np.array([-3, -3, -1])[:, None]
    scores[:, 42, 0] = [1, -4, -2]
    scores[:, 43] = 2
    scores[:, 43, 0] = 1
    times = clock(44)

    broad, _ = policy.rolling(times, scores, relative=False)
    relative, _ = policy.rolling(times, scores, relative=True)
    # Target 0 has one qualifying broad-market vote and two relative votes.
    assert broad[42, 0] == 1
    assert relative[42, 0] == 2
    # Target 1 ties its relative threshold in all members; target 0 has
    # positive own edge in row 43 even though it trails the group.
    assert relative[42, 1] == 0
    assert relative[43, 0] == 0

    flags = np.zeros((44, 8), dtype=bool)
    flags[42, 0] = True
    assert fixed.apply(flags, broad.ravel())[42, 0]
    assert not fixed.apply(flags, relative.ravel())[42, 0]

    for direction in (-1, 1):
        changed = scores.copy()
        changed[:, :, CONTEXT] = direction * 1000
        for mode, expected in ((False, broad), (True, relative)):
            actual, _ = policy.rolling(times, changed, relative=mode)
            np.testing.assert_array_equal(actual, expected)
            assert not actual[:, CONTEXT].any()


@pytest.mark.parametrize(
    "times",
    [
        np.array(0),
        np.array([], dtype=np.int64),
        np.array([0, STEP], dtype=float),
        np.array([0, STEP], dtype=np.uint64),
        np.array([-STEP, 0]),
        np.array([0, 0]),
        np.array([STEP, 0]),
        np.array([0, STEP + 1]),
        np.array([0, 253402300800000]),
    ],
)
def test_rolling_rejects_invalid_evaluation_clocks(times):
    with pytest.raises(ValueError, match="invalid evaluation clock"):
        policy.rolling(times, np.zeros((3, 2, 8)), relative=False)


def test_rolling_rejects_unaligned_forecasts():
    with pytest.raises(ValueError, match="unaligned forecasts"):
        policy.rolling(clock(3), np.zeros((3, 2, 8)), relative=True)


def test_signals_reconstruct_each_policy_from_flattened_member_fields():
    times = clock(43)
    previous = np.full((3, 43, 8), -2.0)
    previous[:, -1] = np.array([-3, -3, -1])[:, None]
    previous[:, -1, 0] = [1, -4, -2]
    normalized = np.full_like(previous, 1)
    normalized[:, -1, 0] = [-3, 1, 1]

    raw = policy.fields(previous, normalized, [-2, -2, -2])
    for key, member in (("previous", previous), ("normalized", normalized)):
        for index, scores in enumerate(member):
            np.testing.assert_array_equal(raw[f"quality_{key}_{index}"], scores.ravel())

    lists = {name: values.tolist() for name, values in raw.items()}
    reconstructed, counts = policy.signals(times, lists)
    assert set(reconstructed) == {"rolling", "relative", "adapt"}
    np.testing.assert_array_equal(counts, np.arange(len(times)))
    for mode, target_votes in (("rolling", 1), ("relative", 2), ("adapt", 1)):
        assert not reconstructed[mode][:-1].any()
        assert reconstructed[mode][-1, 0] == target_votes

    with pytest.raises(ValueError, match="member clock mismatch"):
        policy.fields(previous, normalized[:, :-1], [-2, -2, -2])
