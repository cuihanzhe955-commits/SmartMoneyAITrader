"""Temporal and equal-budget checks for the locked independent comparison."""

import numpy as np
import pytest

from scripts import spot_shadow_tail_equal as eq

NAMES = ["X", "BTCUSDT", "Y", "ETHUSDT", "Z"]


def test_same_slot_budget_and_protected_major_assets_without_future_inputs():
    risk = np.array([0.1, 0.05, 0.9, 0.99, 0.85, 0.91, 0.11, 0.22, 0.31, 0.08, 0.2, 0.7, 0.3, 0.7, 0.6])
    change = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1], dtype=bool)
    old = change.copy()
    selected = eq.allocate(risk, change, NAMES)
    np.testing.assert_array_equal(selected, [0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(selected[:5], eq.allocate(risk[:5], change[:5], NAMES))
    np.testing.assert_array_equal(old, change)


def test_deterministic_ties_and_every_possible_quota():
    for i in range(32):
        signals = np.array([bool(i >> k & 1) for k in range(5)])
        mask = eq.allocate(np.ones(5), signals, NAMES)
        assert mask.sum() == signals.sum()
        assert mask[1] == signals[1] and mask[3] == signals[3]
        quota = int(signals[[0, 2, 4]].sum())
        assert mask[[0, 2, 4]].tolist() == [True] * quota + [False] * (3 - quota)


@pytest.mark.parametrize(
    ("values", "flags", "names"),
    [
        ([0] * 4, [0] * 4, NAMES),
        ([0.9] * 5, [1] * 4, NAMES),
        ([float("nan")] * 5, [0] * 5, NAMES),
        ([0.9] * 5, [1] * 5, ["BTCUSDT", "BTCUSDT", "ETHUSDT", "z", "x"]),
        ([1.1] * 5, [1] * 5, NAMES),
        ([0.4] * 5, [1] * 5, ["BTCUSDT", "X", "Y", "Z", "J"]),
        ([], [], NAMES),
    ],
)
def test_missing_or_untrustworthy_risk_is_not_replaced_by_zero(values, flags, names):
    with pytest.raises(ValueError):
        eq.allocate(np.array(values), np.array(flags, dtype=bool), names)


def test_all_reallocations_and_missed_first_minute_events_remain_visible():
    y, first, old, new = [
        np.array(a, dtype=bool) for a in ([1, 0, 1, 0, 1], [1, 0, 0, 0, 0], [1, 1, 0, 1, 0], [0, 1, 1, 0, 1])
    ]
    v = eq.differences(y, first, old, new)
    assert (v["changed_to"], v["changed_from"], v["gained"], v["lost"], v["delta"]) == (2, 2, 2, 1, 1)
    assert v["rms15"]["first_caught"] == 1 and v["ranked"]["first_caught"] == 0
    assert v["ranked"]["precision"] == 2 / 3
    assert v["rms15"]["recall"] == 1 / 3
    assert v["rms15"]["fp"] == 2
    no_alert = eq.differences(y, first, np.zeros_like(y), np.zeros_like(y))
    assert no_alert["rms15"]["precision"] is None


def test_days_include_ties_and_removed_best_day():
    out = eq.daily(np.array([1, 1, 0, -1, 1, -1, 0]), np.array([1, 1, 2, 2, 3, 3, 4]))
    assert (out["positive"], out["tied"], out["negative"], out["days"]) == (1, 2, 1, 4)
    assert out["best"] == 2 and out["ex_best"] == -1 and out["added"] == 1
    assert out["bounds"][0] < 0 < out["bounds"][1]


def test_ranking_cannot_gain_execution_authority():
    a = dict(delta=3, hits=80, ranked=dict(alerts=35, first_caught=4), rms15=dict(alerts=35, first_caught=4))
    days = dict(added=3, bounds=[0.01, 0.3], ex_best=1)
    report = eq.verdict({"a": a}, a, days)
    assert report["ranking_only"] and report["authority"] == "none"
    a["ranked"]["first_caught"] = 3
    assert "first_minute" in eq.verdict({"a": a}, a, days)["failed"]
    with pytest.raises(ValueError):
        eq.verdict({"a": a}, a, dict(days, added=4))
