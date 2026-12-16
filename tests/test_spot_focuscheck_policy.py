"""Test counterfactual acceptance and execution isolation without loading the archive."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_focuscheck_eval as ev
from scripts import spot_focuscheck_report as report
from scripts import spot_focuscheck_run as runner
from scripts import spot_focusnet_run as train


def panels():
    t = np.arange(1, 11, dtype=np.int64) * 4 * ev.policy.spread.HOUR
    v = {k: np.zeros(len(t) * 8) for k in ev.policy.SAFETY}
    v["eligible"] = np.tile([True, True, False, True, False, True, True, True], len(t))
    v["role_unfamiliar"] = np.zeros(len(t) * 8, dtype=bool)
    raw = {k: np.zeros((len(t), 8)) for k in (*ev.policy.FIELDS, "market_up")}
    raw["pred"][:, 1] = 155
    raw["pred"][:, [2, 4]] = 1300
    raw["breadth"][:] = 0.8
    raw["support"][:] = 1
    v.update(ev.fields({k: a.ravel() for k, a in raw.items()}))
    return t, np.ones((len(t), 721, 8)) * 100, v


def trial():
    b = {
        "net": 5,
        "weekly": dict.fromkeys(range(14), 1),
        "drawdown_pct": 1.2,
        "tickets": 500,
        "without_best_week": 1,
    }
    books = {
        k: {
            level: dict(b, tickets=500 if k == ev.PRIMARY else 40)
            for level in ev.LEVELS
        }
        for k in ev.ARMS
    }
    books[ev.PRIMARY]["exclusions"] = {"robust": True}
    return {
        "books": books,
        "focus_paired": {
            level: {k: {"gain": 1, "excluding_strongest": 0.5} for k in ev.PEERS}
            for level in ev.LEVELS
        },
        "months": {
            m: {ev.PRIMARY: {level: dict(b, tickets=31) for level in ev.LEVELS}}
            for m in ev.archives.MONTHS
        },
    }


@pytest.mark.parametrize(
    "veto",
    [
        "tail_extreme",
        "payoff_extreme",
        "anchor_extreme",
        "role_mixed",
        "fresh_extreme",
        "swing_extreme",
    ],
)
def test_no_veto_bypass_even_when_network_high(veto):
    t, path, v = panels()
    selected = ev.view(t, path, v)
    assert np.argwhere(selected["flags"]).tolist() == [[0, 1], [3, 1], [6, 1], [9, 1]]
    v[veto][1::8] = 0.25
    assert not ev.view(t, path, v)["flags"].any()


def test_future_price_and_other_network_cannot_change_past():
    t, path, v = panels()
    before = ev.view(t, path, v)
    v["swing_truth"] = np.full(80, 9000.0)
    v[ev.prior.PREFIX + "pred"] = np.full(80, -9000.0)
    path[t + 721 * 60000 > t[6], -1] = 50.0
    after = ev.view(t, path, v)
    for k in before:
        np.testing.assert_array_equal(before[k][:7], after[k][:7])


def test_no_approval_from_single_week_or_worse_than_control():
    a = trial()
    b = deepcopy(a)
    assert ev.failures(a, b) == []
    b["books"][ev.PRIMARY]["exclusions"]["robust"] = False
    a["focus_paired"]["base"]["residual_guard"]["gain"] = -1
    a["focus_paired"]["stress"]["conditional"]["excluding_strongest"] = None
    a["books"][ev.PRIMARY]["base"]["drawdown_pct"] = 2.01
    a["months"][ev.archives.MONTHS[0]][ev.PRIMARY]["base"]["tickets"] = 29
    failed = ev.failures(a, b)
    assert "boundary:paired_stress" in failed
    assert "main:base:concentrated_vs_residual_guard" in failed
    assert "main:stress:concentrated_vs_conditional" in failed
    assert "main:base:net_or_dd" in failed
    assert "base:" + ev.archives.MONTHS[0] in failed


def test_excluded_tickets_are_paired_and_same_size():
    def row(i, net):
        return {
            "time": i,
            "index": 1,
            "asset": "A",
            "entry": 100,
            "exit": 101,
            "units": 0.25,
            "net": net,
        }

    a, b, c = row(1, 1), row(2, -3), row(3, 4)
    assert ev.rejections([a, b, c], [a]) == {
        "blocked": 2,
        "blocked_winners": 1,
        "avoided_loss": 3,
        "missed_profit": 4,
    }
    for invalid in ([a, a], [dict(a, units=0.5)], [dict(a, time=4)]):
        with pytest.raises(ValueError):
            ev.rejections([a, b, c], invalid)


def test_workers_are_disjoint_and_only_public_history_can_use_network():
    assert len(train.STAGES) == 1
    assert len(runner.STAGES) == 2
    for slot in (train, runner):
        for name, module, action, _ in slot.STAGES:
            source = slot.command(name, module, action)
            assert ("sys.addaudithook(_offline)" in source) == (
                name != "monthly-history"
            )
            assert (
                "spot_focuscheck_" if slot is runner else "spot_focusnet_"
            ) in source
    with pytest.raises(ValueError):
        runner.command("train", "fit", "run()")
    with pytest.raises(ValueError):
        train.command("monthly-history", "run", "fetch()")
    assert set(ev.ARMS) == set(report.LABELS)
    assert report.fmt(None) == "样本不足"
