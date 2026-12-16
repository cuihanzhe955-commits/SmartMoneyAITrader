"""Boundary checks for the approved severity protocol and paired control attribution."""

import numpy as np
import pytest

from scripts import spot_netprofit_train as costs
from scripts import spot_severity_assess as a
from scripts import spot_severity_eval as ev
from scripts import spot_severity_ledger as ledger
from scripts import spot_severity_verify as verify


def test_state_metric_de_duplicates_labels_for_the_same_decision():
    v = {"environment": np.repeat([0, 2, 1], 8)}
    for k, column in zip(
        ("bear", "neutral", "bull"),
        [[0.6, 0.1, 0.3], [0.1, 0.2, 0.5], [0.3, 0.7, 0.2]],
        strict=True,
    ):
        v["fresh_" + k] = np.repeat(column, 8)
    result = a.market(v, [0.2, 0.7, 0.1])
    assert result["timestamps"] == 3 and result["accuracy"] == 1
    assert result["confusion_rows_true"] == np.eye(3, dtype=int).tolist()
    assert result["prior_accuracy"] == pytest.approx(1 / 3)
    v["environment"][5] = 2
    with pytest.raises(ValueError, match="common market"):
        a.market(v, [0.2, 0.7, 0.1])


def test_event_alert_equality_and_absent_tail_events():
    p = np.array([0.25, 0.2499, 0.26, 0.0])
    s = a.tail_stats(p, np.array([True, True, False, False]))
    assert (s["caught"], s["missed"], s["false_alarms"]) == (1, 1, 1)
    assert s["recall"] == s["precision"] == 0.5
    assert sum(b["n"] for b in s["bins"]) == 4
    empty = a.tail_stats(np.zeros(3), np.zeros(3, bool))
    assert empty["recall"] is None and empty["precision"] is None


def controls():
    dates = np.array([1767398400000, 1768608000000, 1769817600000], dtype=np.int64)
    x = np.linspace(0.0, 1.0, 241)[None, :, None]
    prices = (
        100
        * (1 + x * np.array([0.06, -0.025, 0.012])[:, None, None])
        * np.ones((1, 1, 8))
    )
    y = (prices[:, -1] / prices[:, 0] - 1).ravel() * 10000
    v = {
        "timestamp": dates.repeat(8),
        "truth": y,
        "environment": np.repeat([2, 0, 2], 8),
        "observed_adverse": (1 - prices.min(1) / prices[:, 0]).ravel() * 1e4,
        "drop": (prices[:, 1:].min(1) <= prices[:, 0] * 0.995).ravel(),
        "eligible": ~np.isin(np.arange(24) % 8, [2, 4]),
    }
    for key in ledger.ARMS:
        v[key + "_flag"] = np.arange(len(y)) % 8 == 1
        v[key + "_pred"] = np.full(24, 90.0)
        v[key + "_sd"] = np.full(24, 10.0)
        v[key + "_up"] = np.full(24, 0.7)
        v[key + "_loss"] = np.full(24, 0.5)
        v[key + "_net"] = costs.after_cost(v[key + "_pred"], costs.SLIP)
    v["fresh_pred"] = v["old_pred"].copy()
    v["fresh_extreme"] = np.zeros(24)
    return dates, prices, v, ledger.ARMS


@pytest.mark.parametrize("empty", [False, True])
def test_journal_closes_including_no_trade_month_and_week_removed(empty):
    stamps, paths, v, arms = controls()
    v["joint_flag"][9] = False
    v["fresh_extreme"][9] = 0.25
    if empty:
        v["joint_flag"][:] = False
        v["fresh_extreme"][:] = 0.25
    verify.decisions(v)
    assets = ["A", "B", "BTCUSDT", "D", "ETHUSDT", "F", "G", "H"]
    batch = (stamps, paths, v, arms)
    totals = ev.score.analyze(batch, assets)
    rows = [r for arm in arms for r in ev.score.tickets(batch, assets, arm)]
    flags = ledger._masks(v, stamps, paths)
    books, changes = ledger._books(stamps, paths, flags, totals)
    weeks = ev.verify_weeks(rows, books)
    result = verify.paired_weeks(stamps, weeks)
    after = books["joint"]["base"]
    assert result["scheduled"] == 3 and result["resample_95"] is None
    assert changes["base"]["roles_memory_to_joint"]["added"]["n"] == 0
    if empty:
        assert after["net"] == after["drawdown_pct"] == 0
        assert after["status"] == "cash_only" and after["without_best_week"] is None
        assert after["excluded_best_week"] is None
    else:
        assert after["tickets"] == 2
        assert after["excluded_best_week"]["tickets"] == 1
        assert after["without_best_week"] == pytest.approx(
            after["excluded_best_week"]["net"]
        )
        assert result["delta"] == pytest.approx(
            changes["base"]["roles_memory_to_joint"]["delta"]
        )
    v["joint_flag"][9] = True
    with pytest.raises(ValueError, match="joint gate"):
        verify.decisions(v)


def test_week_is_based_on_utc_entry_not_signal_or_exit():
    rows = [
        {
            "arm": "x",
            "entry_ms": int(np.datetime64(t, "ms").astype(np.int64)),
            "cashflows": {"base": {"net": n}},
        }
        for t, n in [
            ("2026-11-22T23:59", 2.0),
            ("2026-11-23T00:00", -1.0),
            ("2026-11-23T04:00", 0.25),
        ]
    ]
    summary = a.weeks(rows, "x")
    assert summary["best"] == "2026-W47" and summary["without_best_week"] == -0.75
    assert a.weeks(rows[1:], "x")["without_best_week"] is None


def test_resampling_includes_idle_weeks_and_is_reproducible():
    ts = 1767398400000 + np.arange(23) * 7 * 86400000
    before = {ledger.comparison.week(int(t)): -1.0 for t in ts[:5]}
    weeks = {"roles_memory": {"weeks": before}, "joint": {"weeks": {}}}
    metadata = verify.paired_weeks(ts, weeks)
    assert metadata["scheduled"] == 23 and metadata["changed"] == 5
    assert metadata["better"] == 5 and metadata["worse"] == 0
    assert metadata["resample_95"] is not None
    assert metadata == verify.paired_weeks(ts, weeks)
