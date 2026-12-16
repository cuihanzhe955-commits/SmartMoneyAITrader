"""Reject attractive results that come from a lone week or from skipping everything."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_quality_eval as ev
from scripts import spot_quality_panel as panel
from scripts import spot_quality_policy as policy


def test_paired_result_does_not_confuse_best_week_with_best_improvement():
    book = {
        "net": 2.0,
        "weekly": {"W1": 1.5, "W2": 0.5},
        "best_week": "W1",
        "without_best_week": 0.5,
    }
    ref = {"net": 1.2, "weekly": {"W1": 1.5, "W2": -0.3}}
    d = ev.paired(book, ref)
    assert d["gain"] == pytest.approx(0.8)
    assert d["excluding_strongest"] == pytest.approx(0)
    assert d["same_cut"]["gain"] == pytest.approx(0.8)


def test_calendars_merge_in_time_order_with_identical_per_asset_state():
    def group(minutes):
        t = np.array(minutes, dtype=np.int64) * 60000
        paths = np.broadcast_to(t[:, None, None], (len(t), 721, 8))
        fields = {
            "timestamp": t.repeat(8),
            "key": t.repeat(8) + np.tile(np.arange(8), len(t)),
        }
        return ((t, paths, fields), (t.copy(), paths.copy()))

    primary = group([0, 4800])
    extra = group([1000, 1240])
    (t, paths, v), ref, mask = panel.merge_for_history(primary, extra)
    assert mask.tolist() == [False, True, True, False]
    assert np.array_equal(v["key"].reshape(-1, 8)[mask].ravel(), extra[0][-1]["key"])
    assert np.array_equal(t, ref[0]) and np.array_equal(paths, ref[1])
    with pytest.raises(ValueError):
        panel.merge_for_history(primary, group([720]))


def test_no_approval_for_no_trades_or_missing_ex_best_even_on_positive_main():
    p = {
        "primary": "quality",
        "comparison": "relay",
        "controls": list(policy.NAMES[:-1]),
    }
    levels = ("base", "stress")
    q = {
        "net": 3.0,
        "drawdown_pct": 1.0,
        "without_best_week": 2.0,
        "tickets": 32,
        "weekly": {str(i): 0.25 for i in range(12)},
    }
    accounts = {
        k: {s: {**q, "net": 2.0, "tickets": 31} for s in levels} for k in policy.NAMES
    }
    accounts["quality"] = {s: q.copy() for s in levels}
    g = {"gain": 1.0, "excluding_strongest": 0.8}
    main = {
        "books": accounts,
        "paired": {s: {"peer": g, "relay": g} for s in levels},
        "filtered": {"quality": {s: {"retained": 0.75} for s in levels}},
        "months": {"unit": accounts},
        "entry_forecast": {
            "relay": {"direction": 0.52, "mae_bp": 10.0},
            "router": {"direction": 0.50, "mae_bp": 11.0},
        },
    }
    extra = deepcopy(main)
    assert ev.checks(p, main, extra) == []
    extra["books"]["quality"]["base"]["without_best_week"] = None
    extra["filtered"]["quality"]["base"]["retained"] = None
    extra["paired"]["stress"]["peer"]["excluding_strongest"] = 0.0
    failed = ev.checks(p, main, extra)
    assert "boundary:base:net_or_dd" in failed
    assert "boundary:base:overfilter" in failed
    assert "boundary:stress:concentrated_vs_peer" in failed
