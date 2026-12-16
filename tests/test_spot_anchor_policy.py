"""Causal evaluation of new arms independent of the prior signed forecast."""

import numpy as np
import pytest

from scripts import spot_anchor_policy as p


def panel():
    t = np.arange(20, dtype=np.int64) * 14_400_000 + 1767225600000
    n = len(t) * 8
    v = {
        k: np.zeros(n)
        for k in (*p.SAFETY, "anchor_loss", "anchor_excess", "anchor_extreme")
    }
    v["eligible"] = p.old.scope(n)
    v["role_unfamiliar"] = np.zeros(n, bool)
    paths = np.full((len(t), 721, 8), 100.0)
    return t, paths, v


def test_feedback_log_and_time_mask_are_not_trade_conditioned():
    t, paths, v = panel()
    forecast = np.full((len(t), 8), 150.0)
    paths[1, -1, 2] = 1.0
    debit, counts = p.history_check(t, forecast, paths)
    assert counts[:5].tolist() == [0, 0, 0, 0, 0]
    assert counts[5] == 1 and debit[5] == pytest.approx(10.0)
    assert debit[-1] > debit[5]
    assert v["eligible"].sum() == 6 * len(t)


def test_late_price_mutations_only_change_subsequent_eligible_debits():
    t, paths, _ = panel()
    z = np.zeros((len(t), 8))
    clean, _ = p.history_check(t, z, paths)
    paths[7, -1, :] = 80.0
    changed, _ = p.history_check(t, z, paths)
    assert np.array_equal(clean[:11], changed[:11]) and changed[11] > clean[11]


def test_blocked_market_can_remain_in_cash_without_fake_profit():
    t, _, v = panel()
    v["swing_extreme"][:] = 0.25
    pick, _, _, schedule, safe = p.select(v, np.full(len(t) * 8, 500.0), t)
    assert not (pick.any() or schedule.any() or safe.any())


def test_delayed_debit_cannot_make_a_losing_forecast_positive():
    t, _, v = panel()
    pred = np.tile([62.0, 32.0, 500.0, 61.0, 500.0, 30.0, 0.0, 8.0], len(t))
    initial = p.select(v, pred, t)
    blocked = p.select(v, pred - 15.0, t)
    assert initial[3][:, 0].sum() == 7 and not blocked[0].any()
    assert np.all(initial[2] > blocked[2])


def test_gate_remains_fail_closed_with_empty_challenger():
    b = {
        "book": {
            "net": 10,
            "drawdown_pct": 1.0,
            "mean": 1.0,
            "without_best_week": 3.0,
            "without_best_ticket": 6.0,
        },
        "basket": {"net": -1.0},
        "without_best_asset": 3.0,
    }
    arm = {level: b for level in p.economics.LEVELS}
    weaker = {
        level: {**b, "book": {**b["book"], "net": 5.0, "mean": 0.1}}
        for level in p.economics.LEVELS
    }
    stats = {
        "traded": 31,
        "mae": 22.0,
        "flat_mae": 25.0,
        "direction": 0.6,
        "prior_direction": 0.55,
        "chosen_forecast_bp": 100.0,
        "chosen_real_bp": 90.0,
        "risk": {"caught": 4, "events": 8, "brier": 0.12},
        "constant": {"caught": 0, "brier": 0.13},
    }
    base = {
        "long": {"swing": weaker},
        "short": {},
        "metrics": {**stats, "mae": 24.0, "chosen_real_bp": 72.0},
        "monthly": {"a": {"coverage": {"coverage": 1.0}}},
    }
    test = {
        "adaptive": {"metrics": stats, "books": arm},
        "static": {"metrics": stats, "books": weaker},
    }
    assert p.verdict(base, {"a": test}, test)["passed"]
    stats["traded"] = 0
    no_trades = p.verdict(base, {"a": test}, test)
    assert not no_trades["passed"] and "selection_bias" in no_trades["failures"]
    stats["traded"] = 31
    b["without_best_asset"] = 0
    assert (
        "stress:asset_concentration" in p.verdict(base, {"a": test}, test)["failures"]
    )
