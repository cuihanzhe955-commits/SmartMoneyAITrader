"""Regression and simulated acceptance checks for the factor experiment."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_conditional_eval as ev
from scripts import spot_conditional_run as runner


def sample(n=32):
    v = {k: np.zeros(n * 8) for k in ev.policy.SAFETY}
    v["eligible"] = np.tile([True, True, False, True, False, True, True, True], n)
    v["role_unfamiliar"] = np.zeros(n * 8, bool)
    v["swing_truth"] = np.zeros(8 * n)
    scores = {k: np.zeros((n, 8)) for k in ev.policy.FIELDS}
    scores["pred"][:, 0] = 150
    scores["pred"][:, [2, 4]] = 700
    scores["breadth"][:] = 0.8
    scores["support"][:] = 1
    scores["market_up"] = np.full((n, 8), 0.5)
    v.update(ev.forecast_fields({k: x.ravel() for k, x in scores.items()}))
    t = np.arange(1, n + 1, dtype=np.int64) * 4 * ev.policy.spread.HOUR
    return t, np.ones((n, 721, 8)) * 100, v


@pytest.mark.parametrize(
    "veto",
    [
        "anchor_extreme",
        "role_mixed",
        "tail_extreme",
        "fresh_extreme",
        "payoff_extreme",
        "swing_extreme",
        "role_unfamiliar",
    ],
)
def test_market_head_never_overrides_veto(veto):
    t, prices, v = sample(4)
    assert np.argwhere(ev.select(t, prices, v)["flags"]).tolist() == [[0, 0], [3, 0]]
    v[veto][::8] = True if veto == "role_unfamiliar" else 0.25
    assert not ev.select(t, prices, v)["flags"].any()


def test_unavailable_future_and_risk_debit():
    t, prices, v = sample()
    before = ev.select(t, prices, v)
    last = 20
    unsettled = t + 721 * 60000 > t[last]
    prices[unsettled, -1] = 70
    v["swing_truth"][unsettled.repeat(8)] = -3000
    later = ev.select(t, prices, v)
    for k, value in before.items():
        assert np.array_equal(value[: last + 1], later[k][: last + 1])
    v[ev.PREFIX + "pred"][::8] = 49
    assert not ev.select(t, prices, v)["flags"].any()


def test_pnl_attribution_excludes_context_and_charges_once():
    t, paths, v = sample(4)
    selected = ev.select(t, paths, v)
    mask = np.ones(4, bool)
    v["swing_truth"].reshape(-1, 8)[:, 0] = 120
    a = ev.control.attribution(selected, mask, v)
    v["swing_truth"].reshape(-1, 8)[:, [2, 4]] = 6000
    assert a == ev.control.attribution(selected, mask, v)
    expected = 2 * ((10120 * 0.9985 * 0.999) / (1.0015 * 1.001) - 10000)
    assert a["active_total_bp"] == pytest.approx(expected)
    assert a["active_market_bp"] + a["active_relative_bp"] == pytest.approx(expected)


def test_no_unplanned_worker():
    for name, module, action, _done in runner.STAGES:
        source = runner.command(name, module, action)
        assert ("sys.addaudithook(_offline)" in source) == (name != "monthly-history")
    with pytest.raises(ValueError):
        runner.command("monthly-history", "run", "run()")


def test_weak_or_concentrated_result_cannot_pass():
    base = {
        "tickets": 500,
        "without_best_week": 2,
        "net": 4,
        "drawdown_pct": 1,
        "weekly": dict.fromkeys(range(12), 1),
    }
    r = {
        "books": {
            k: {
                level: {**base, "tickets": 500 if k == "conditional" else 400}
                for level in ev.LEVELS
            }
            for k in ("conditional", "choice", "spread")
        },
        "conditional_paired": {
            level: {k: {"gain": 2, "excluding_strongest": 1} for k in ev.BASELINES}
            for level in ev.LEVELS
        },
        "months": {
            m: {"conditional": {level: {**base, "tickets": 32} for level in ev.LEVELS}}
            for m in ev.fit.archives.MONTHS
        },
    }
    other = deepcopy(r)
    assert ev.failures(r, other) == []
    other["books"]["conditional"]["base"]["without_best_week"] = None
    r["conditional_paired"]["stress"]["choice"]["excluding_strongest"] = -1
    r["months"][ev.fit.archives.MONTHS[-1]]["conditional"]["base"]["tickets"] = 29
    r["conditional_paired"]["base"]["factor"]["gain"] = -1
    failures = ev.failures(r, other)
    assert "main:base:concentrated_vs_factor" in failures
    assert "boundary:base:net_or_dd" in failures
    assert "main:stress:concentrated_vs_choice" in failures
    assert "base:" + ev.fit.archives.MONTHS[-1] in failures


def test_direction_reports_sign_and_brier_not_order_probabilities():
    p = np.broadcast_to(np.array([[0.8], [0.3], [0.6]]), (3, 8)).copy()
    y = np.array([40, -500, 0])
    r = ev.directional(p, y)
    assert r["brier"] == pytest.approx((0.04 + 0.09 + 0.36) / 3)
    assert r["positive_fraction"] == pytest.approx(1 / 3)
    assert r["sign_accuracy"] == pytest.approx(2 / 3)
    assert r["no_rise_accuracy"] == pytest.approx(2 / 3)
    for invalid in (-1, np.nan, 0.82, 1.1):
        p[0, 1] = invalid
        with pytest.raises(ValueError):
            ev.directional(p, y)


def test_prediction_prefix_isolated_and_market_label_never_used_for_decisions():
    t, prices, v = sample(7)
    original = ev.select(t, prices, v)
    v[ev.control.PREFIX + "pred"] = np.zeros(56) - 100
    v[ev.PREFIX + "market_up"][:] = 1
    v["swing_truth"][:] = -7000
    current = ev.select(t, prices, v)
    for k, expected in original.items():
        np.testing.assert_array_equal(current[k], expected)
