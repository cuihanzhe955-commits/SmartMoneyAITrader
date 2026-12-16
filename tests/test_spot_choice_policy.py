"""Offline gates for the cash objective, fixed risk budget, timing and attribution."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_choice_archives as archives
from scripts import spot_choice_audit as audit
from scripts import spot_choice_eval as ev
from scripts import spot_choice_policy as policy
from scripts import spot_choice_run as job


def known_scores(n):
    inputs = {k: np.zeros(8 * n) for k in policy.SAFETY}
    inputs["role_unfamiliar"] = np.zeros(8 * n, bool)
    inputs["eligible"] = np.tile([True, True, False, True, False, True, True, True], n)
    times = np.arange(1, n + 1, dtype=np.int64) * 4 * policy.spread.HOUR
    scores = [np.zeros((n, 8)) for _ in range(5)]
    scores[0][:, 0] = 150.0
    scores[1][:] = 0.8
    scores[2][:] = 1.0
    return times, inputs, scores


@pytest.mark.parametrize(
    "key",
    [
        "role_mixed",
        "anchor_extreme",
        "swing_extreme",
        "tail_extreme",
        "fresh_extreme",
        "payoff_extreme",
        "role_unfamiliar",
    ],
)
def test_cash_head_cannot_cancel_earlier_veto(key):
    t, known, s = known_scores(4)
    baseline = policy.choose(t, known, *s)
    assert np.argwhere(baseline["flags"]).tolist() == [[0, 0], [3, 0]]
    known[key][::8] = True if key == "role_unfamiliar" else 0.25
    s[3][:, 0] = 999
    assert not policy.choose(t, known, *s)["flags"].any()


def test_fee_reserve_confirmation_and_context_cannot_be_ignored():
    t, known, s = known_scores(4)
    s[0][:, [2, 4]] = 2000.0
    s[0][0, 0] = 49.0
    s[0][1, 0] = 53.0
    known["swing_loss"][8] = 1.0
    s[1][2, 0] = 0.5
    z = policy.choose(t, known, *s)
    assert np.argwhere(z["flags"]).tolist() == [[3, 0]]
    assert z["net"][0, 0] < 0 and z["net"][1, 0] > 0 and z["margin"][1, 0] < 0
    info = policy.funnel(z, np.ones(4, bool), np.zeros(32))
    assert [
        info[k]
        for k in (
            "universe",
            "safe",
            "after_cost",
            "after_reserve",
            "allowed_times",
            "single_unsustained_times",
            "trades",
        )
    ] == [24, 24, 3, 2, 2, 1, 1]
    for i, v in ((0, np.nan), (1, 1.1), (4, -0.01)):
        bad = deepcopy(s)
        bad[i][0, 0] = v
        with pytest.raises(ValueError):
            policy.choose(t, known, *bad)


def test_unsettled_exits_and_raw_future_prices_do_not_change_entry():
    n = 32
    t, known, s = known_scores(n)
    paths = np.ones((n, 721, 8)) * 100.0
    for prefix in ("spread_", policy.KEY):
        known.update(
            {
                prefix + k: x.ravel().copy()
                for k, x in zip(policy.FIELDS, s, strict=True)
            }
        )
    for k in ("anchor_pred", "tide_pred"):
        known[k] = known["spread_pred"].copy()
    known["swing_truth"] = np.zeros(n * 8)
    unchanged = policy.selection(t, paths, known)
    last = 19
    future = t + 721 * 60_000 > t[last]
    paths[future, -1] = 130.0
    known["swing_truth"][future.repeat(8)] = 3000.0
    changed = policy.selection(t, paths, known)
    for key in unchanged:
        for field in ("flags", "margin", "pred"):
            np.testing.assert_array_equal(
                unchanged[key][field][: last + 1], changed[key][field][: last + 1]
            )
    # The unchanged old model is a control for mixing alone.
    for x, y in (("choice", "solo"), ("choice_blend", "spread")):
        np.testing.assert_array_equal(unchanged[x]["flags"], unchanged[y]["flags"])


def test_split_loss_and_missed_profit_without_double_counting():
    def ticket(i, net):
        return {
            "time": i,
            "entry_ms": i + 60000,
            "asset": "X",
            "index": 1,
            "week": "2026-W01",
            "level": "base",
            "entry": 1.0,
            "units": 1.0,
            "spent": 1.0,
            "hold_minutes": 720,
            "net": net,
        }

    before = [ticket(i, v) for i, v in enumerate((0.53, -0.92, -0.37, 1.0, -0.4))]
    after = [
        {**old, "net": v, "hold_minutes": 240}
        for old, v in zip(before, (-0.28, -0.06, 0.06, 0.8, -0.5), strict=True)
    ]
    d = audit.decompose(before, after)
    assert d["loss_saved"] == pytest.approx(1.23)
    assert d["new_loss"] == pytest.approx(0.38)
    assert d["profit_added"] == pytest.approx(0.06)
    assert d["profit_missed"] == pytest.approx(0.73)
    assert d["gain"] == pytest.approx(0.18)
    assert d["rescued"] == d["turned_loss"] == 1
    with pytest.raises(ValueError):
        audit.decompose(before, list(reversed(after)))


def test_only_public_monthly_files_and_frozen_groups():
    p = {
        "groups": {k: list(v) for k, v in archives.GROUPS.items()},
        "months": list(archives.MONTHS),
        "targets": list(archives.TARGETS),
    }
    sources = archives.sources(p)
    assert len(sources) == 196 and len(archives.TARGETS) == 12
    assert set(archives.GROUPS["A"]) & set(archives.GROUPS["B"]) == {
        "BTCUSDT",
        "ETHUSDT",
    }
    assert (
        sum(path.parent == archives.ROOT / "public" for path in sources.values()) == 168
    )
    assert all(
        u.startswith("https://data.binance.vision/data/spot/monthly/klines/")
        for u in sources
    )
    for name, module, call, _ in job.STAGES:
        cmd = job.command(name, module, call)
        assert ("sys.addaudithook(_offline)" in cmd) == (name != "monthly-history")
        assert "spot_choice_" in cmd and "_worker(False)" in cmd
    with pytest.raises(ValueError):
        job.command("monthly-history", "fit", "run()")
    with pytest.raises(ValueError):
        archives.sources({**p, "targets": list(reversed(p["targets"]))})


def test_can_reject_concentrated_win_and_sparse_coverage():
    p = {
        "primary": "choice",
        "comparison": "spread",
        "controls": [k for k in policy.NAMES if k != "choice"],
    }
    b = {
        "net": 1.0,
        "without_best_week": 0.4,
        "drawdown_pct": 1.5,
        "tickets": 32,
        "weekly": {i: 1.0 for i in range(12)},
    }
    books = {
        name: {lv: {**b, "tickets": 32 if name == "choice" else 20} for lv in ev.LEVELS}
        for name in policy.NAMES
    }
    main = {
        "books": books,
        "months": {"Jan": books},
        "choice_paired": {
            lv: {
                name: {"gain": 1.0, "excluding_strongest": 0.4}
                for name in ("peer", "spread", "solo")
            }
            for lv in ev.LEVELS
        },
    }
    extra = deepcopy(main)
    assert ev.checks(p, main, extra) == []
    main["books"]["choice"]["stress"]["tickets"] = 3
    extra["books"]["choice"]["base"]["without_best_week"] = None
    extra["choice_paired"]["stress"]["solo"]["excluding_strongest"] = -0.5
    assert set(ev.checks(p, main, extra)) == {
        "stress:coverage",
        "stress:Jan",
        "boundary:base:net_or_dd",
        "boundary:stress:concentrated_vs_solo",
    }
