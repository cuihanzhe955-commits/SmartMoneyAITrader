import numpy as np
import pytest

from scripts import spot_exitguard_policy as policy
from scripts.spot_tide_model import after_cost


def test_target_compares_next_minute_fills_without_recharging_entry_costs():
    bars = np.full((722, 8), 100.0)
    bars[1] = 50.0
    bars[240] = 200.0
    bars[720] = 300.0
    bars[241] = 50.0
    bars[721, :3] = [50.005, 49.995, 50.0]
    bars[721, 3:] = 55.0

    decoded = after_cost(policy.target(bars, np.array([0], dtype=np.int64)))

    np.testing.assert_allclose(
        decoded, [1, -1, 0, 1000, 1000, 1000, 1000, 1000], atol=1e-8, rtol=0
    )


@pytest.mark.parametrize(
    ("length", "bad_price_at", "error"),
    [
        (721, None, "incomplete hold"),
        (722, 241, "invalid exit prices"),
        (722, 721, "invalid exit prices"),
    ],
)
def test_target_rejects_missing_or_invalid_fill(length, bad_price_at, error):
    bars = np.full((length, 8), 100.0)
    if bad_price_at is not None:
        bars[bad_price_at, 0] = 0.0
    with pytest.raises(ValueError, match=error):
        policy.target(bars, np.array([0]))


def test_features_take_decision_at_four_hours_and_ignore_next_minute(monkeypatch):
    bars = np.ones((244, 8))
    tape = np.zeros_like(bars)
    bars[240] = np.arange(8) + 10
    tape[240] = np.arange(8) + 20
    indices = np.array([0])

    def closed_features(prices, volumes, requested, norm, origin):
        assert origin == 123
        assert norm == {"fixture": True}
        selected = prices[requested].ravel(), volumes[requested].ravel()
        return np.column_stack(selected), None

    monkeypatch.setattr(policy.data, "features", closed_features)
    expected = np.column_stack((bars[240], tape[240]))
    norm = {"fixture": True}
    np.testing.assert_array_equal(
        policy.features(bars, tape, indices, norm, 123), expected
    )
    bars[241:] = 10000
    tape[241:] = 20000
    np.testing.assert_array_equal(
        policy.features(bars, tape, indices, norm, 123), expected
    )
    with pytest.raises(ValueError, match="missing recheck"):
        policy.features(bars[:240], tape[:240], indices, norm, 123)


def test_features_reject_batch_that_changes_at_decision_prefix(monkeypatch):
    bars = np.ones((242, 8))
    bars[-1] = 2.0

    def leaked_features(prices, tape, requested, norm, origin):
        return np.tile(prices[-1], len(requested)).reshape(-1, 1), None

    monkeypatch.setattr(policy.data, "features", leaked_features)
    with pytest.raises(ValueError, match="future price in review"):
        policy.features(bars, np.zeros_like(bars), np.array([0]), None, 0)


def test_durations_count_strictly_negative_votes_on_selected_asset_only():
    mask = np.zeros((4, 8), dtype=bool)
    mask[[0, 1, 2], [0, 1, 3]] = True
    scores = np.full((3, 4, 8), -99.0)
    scores[:, 0, 0] = [-1.0, -1.0, 10.0]
    scores[:, 1, 1] = [-1.0, 0.0, -0.0]
    scores[:, 2, 3] = [0.0, 0.0, 0.0]

    durations, votes = policy.durations(mask, scores)

    np.testing.assert_array_equal(votes, [2, 1, 0, 0])
    np.testing.assert_array_equal(durations, [240, 720, 720, 720])
    assert durations.dtype == np.int64


def test_durations_reject_malformed_inputs():
    mask = np.zeros((1, 8), dtype=bool)
    scores = np.zeros((3, 1, 8))
    bad_masks = [mask[:, :7], mask.astype(np.int64), mask.copy(), mask.copy()]
    bad_masks[2][0, [0, 1]] = True
    bad_masks[3][0, 2] = True
    for invalid in bad_masks:
        with pytest.raises(ValueError, match="invalid allocation"):
            policy.durations(invalid, scores)
    nonfinite = scores.copy()
    nonfinite[0, 0, 0] = np.nan
    for invalid in (scores[:2], nonfinite, scores.astype(str)):
        with pytest.raises(ValueError, match="invalid continuation scores"):
            policy.durations(mask, invalid)
