"""Regression and simulated acceptance checks for the factor experiment."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_factor_eval as ev
from scripts import spot_factor_roster as roster
from scripts import spot_factor_run as runner
from scripts import spot_factor_train as training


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
    a = ev.attribution(selected, mask, v)
    v["swing_truth"].reshape(-1, 8)[:, [2, 4]] = 6000
    assert a == ev.attribution(selected, mask, v)
    expected = 2 * ((10120 * 0.9985 * 0.999) / (1.0015 * 1.001) - 10000)
    assert a["active_total_bp"] == pytest.approx(expected)
    assert a["active_market_bp"] + a["active_relative_bp"] == pytest.approx(expected)


def test_roster_is_ordered_and_does_not_swap_coins_on_results():
    chosen = {group: pool[:6] for group, pool in roster.POOLS.items()}
    groups = roster.roster(chosen)
    assert all((a[2], a[4]) == ("BTCUSDT", "ETHUSDT") for a in groups.values())
    assert len(set(groups["A"] + groups["B"])) == 14
    for broken in (chosen["A"][:5], list(reversed(chosen["A"])), ["BTC"] * 6):
        with pytest.raises(ValueError):
            roster.roster({**chosen, "A": broken})


@pytest.mark.parametrize(
    "mode",
    [
        "",
        "87, 1, 76, 4096, Not Active, Active",
        "85, 1, 74, 4000, Not Active, Not Active",
    ],
)
def test_hot_or_unknown_gpu_cannot_be_selected(mode, monkeypatch):
    monkeypatch.setattr(training.capacity, "sample", lambda: mode)
    assert training.device_for_block(None) == "cpu"


def test_gpu_used_when_safely_available(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        training.capacity, "sample", lambda: "65, 21, 12, 4096, Not Active, Not Active"
    )
    assert (
        training.device_for_block(
            SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        )
        == "cuda"
    )
    assert (
        training.device_for_block(
            SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        )
        == "cpu"
    )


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
                level: {**base, "tickets": 500 if k == "factor" else 400}
                for level in ev.LEVELS
            }
            for k in ("factor", "choice", "spread")
        },
        "factor_paired": {
            level: {k: {"gain": 2, "excluding_strongest": 1} for k in ev.BASELINES}
            for level in ev.LEVELS
        },
        "months": {
            m: {"factor": {level: {**base, "tickets": 32} for level in ev.LEVELS}}
            for m in ev.fit.archives.MONTHS
        },
    }
    other = deepcopy(r)
    assert ev.failures(r, other) == []
    other["books"]["factor"]["base"]["without_best_week"] = None
    r["factor_paired"]["stress"]["choice"]["excluding_strongest"] = -1
    r["months"][ev.fit.archives.MONTHS[-1]]["factor"]["base"]["tickets"] = 29
    failures = ev.failures(r, other)
    assert "boundary:base:net_or_dd" in failures
    assert "main:stress:concentrated_vs_choice" in failures
    assert "base:" + ev.fit.archives.MONTHS[-1] in failures
