"""Attribute time selection without mistaking a retrospective placebo for a signal."""

import numpy as np
import pytest

from scripts import spot_shadow_tail_timing as timing


def test_matched_expectation_holds_day_asset_and_quota_separate():
    day = np.array([1, 1, 1, 1, 1, 2, 2, 2])
    asset = np.array([0, 0, 0, 1, 1, 0, 0, 2])
    k = np.array([1, 1, 2, 1, 1, 1, 1, 1])
    flag = np.array([1, 0, 1, 0, 0, 1, 1, 0], dtype=bool)
    y = np.array([1, 1, 1, 1, 0, 1, 0, 1], dtype=bool)
    exp = timing.expected(day, asset, k, flag, y, np.ones_like(flag))
    assert exp.tolist() == pytest.approx([0.5, 0.5, 1, 0, 0, 1, 0, 0])
    assert exp.sum() == pytest.approx(3.0)
    y[:] = False
    assert timing.expected(day, asset, k, flag, y, np.ones_like(flag)).sum() == 0


def test_protected_majors_do_not_contribute_to_reallocation_credit():
    arr = np.ones(4, dtype=int)
    y = np.array([1, 0, 1, 0], dtype=bool)
    flag = np.array([1, 0, 0, 1], dtype=bool)
    matched = timing.expected(arr, arr, arr, flag, y, np.zeros_like(y))
    np.testing.assert_array_equal(matched, [1.0, 0.0, 0.0, 0.0])


def test_dynamic_ranks_use_only_the_current_snapshot_static_control_is_fixed():
    names = ["BTCUSDT", "a", "b", "ETHUSDT"]
    score = np.array([0.9, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.9])
    flags = np.array([1, 1, 0, 0, 0, 0, 1, 1], dtype=bool)
    prices = np.array([0.1, 0.7, 0.1, 0.2])
    out = timing.policies(score, flags, names, prices)
    np.testing.assert_array_equal(out["selected"], [1, 0, 1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(out["static"], [1, 1, 0, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(out["quota"], np.ones(8))
    np.testing.assert_array_equal(out["focus"], [0, 1, 1, 0, 0, 1, 1, 0])
    earlier = timing.policies(score[:4], flags[:4], names, prices)
    for key in earlier:
        np.testing.assert_array_equal(earlier[key], out[key][:4])


def test_fractional_placebo_not_rounded_and_all_days_count():
    merged = timing.evidence(np.array([0, 0, 1, 2]), np.array([0.67, 0.2, 0.0, -0.54]))
    assert merged["days"] == 3 and merged["positive"] == merged["negative"] == 1
    assert merged["added"] == pytest.approx(0.33)
    assert merged["excluding_best"] == pytest.approx(-0.54)


def test_no_recommendation_on_asset_harm_even_with_positive_total():
    r = {
        "ranked": {"alerts": 10, "first_caught": 2},
        "rms15": {"alerts": 10, "first_caught": 1},
        "static": {"alerts": 10},
        "vs_static": 5,
        "vs_expected": 1.05,
        "first_vs_expected": 1.2,
        "delta": 6,
    }
    intervals = {k: {"bounds": [0.2, 0.3]} for k in ("static", "expected")}
    coins = {"a": {"delta": 7}, "b": {"delta": -1}}
    decision = timing.verdict({"m": r}, r, coins, intervals)
    assert decision["timing_only"] and not decision["consistent_gain"]
    assert set(decision["gain_failures"]) == {"concentration", "harm:b"}
    intervals["expected"]["bounds"][0] = 0
    assert not timing.verdict({"m": r}, r, coins, intervals)["timing_only"]
    r["static"]["alerts"] = 9
    with pytest.raises(ValueError, match="different budgets"):
        timing.verdict({"m": r}, r, coins, intervals)
