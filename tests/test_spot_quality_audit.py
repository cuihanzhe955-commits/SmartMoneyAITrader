"""Cash flow, beginning of week, missing prices, and resumed-run checks."""

from datetime import UTC, datetime

import pytest

from scripts import spot_quality_audit as audit


def position(day, peak=102.0):
    t = int(datetime(2026, 1, day, 20, tzinfo=UTC).timestamp() * 1000)
    units = 25 / (100 * 1.001 * 1.0015)
    fee = units * (100 * 1.0015 + peak * 0.9985) * 0.001
    gross = units * (peak - 100)
    slip = units * (peak + 100) * 0.0015
    rec = {
        "time": t,
        "entry_ms": t + 60000,
        "exit_ms": t + 721 * 60000,
        "index": 0,
        "week": f"2026-W{(day - 5) // 7 + 2:02d}",
        "asset": "TESTUSDT",
        "entry": 100.0,
        "exit": peak,
        "spent": 25.0,
        "units": units,
        "fee": fee,
        "slip": slip,
        "gross": gross,
        "net": gross - fee - slip,
        "options": 2,
        "level": "base",
    }
    return rec


def sample():
    a = position(11)
    b = position(12, 103.0)
    paths = []
    for z in [a, b]:
        i = 0 if z == a else 1440
        paths.extend([100.0] * (i - len(paths)))
        paths.extend([100.0, 80.0] + [z["exit"]] * 719)
    return [a, b], {("TESTUSDT", 2026, 1): (a["time"], paths)}


def test_independent_audit_marks_intratrade_dip_and_uses_decision_week():
    rows, prices = sample()
    net, drawdown, weekly = audit.recompute(rows, prices, "base")
    assert net > 0 and drawdown > 1
    assert weekly == {"2026-W02": rows[0]["net"], "2026-W03": rows[1]["net"]}
    _, dd, _ = audit.recompute(rows[:1], prices, "base")
    book = {
        "tickets": 2,
        "weekly": weekly,
        "net": net,
        "drawdown_pct": drawdown,
        "best_week": "2026-W03",
        "without_best_week": rows[0]["net"],
        "excluded_best_week": {"tickets": 1, "drawdown_pct": dd},
    }
    assert audit.certify(rows, prices, "base", book)["remaining"] == 1
    with pytest.raises(ValueError):
        audit.certify(rows, prices, "base", {**book, "without_best_week": net})


@pytest.mark.parametrize(
    "key",
    [
        "entry_ms",
        "exit_ms",
        "entry",
        "exit",
        "fee",
        "slip",
        "spent",
        "net",
        "gross",
        "units",
    ],
)
def test_mispriced_journal_rejected(key):
    rows, prices = sample()
    rows[0][key] += 1
    with pytest.raises(ValueError):
        audit.recompute(rows, prices, "base")


def test_one_week_only_is_not_positive_evidence():
    rows, prices = sample()
    rows = rows[:1]
    net, dd, w = audit.recompute(rows, prices, "base")
    book = {
        "tickets": 1,
        "weekly": w,
        "net": net,
        "drawdown_pct": dd,
        "best_week": "2026-W02",
        "without_best_week": None,
    }
    assert audit.certify(rows, prices, "base", book)["remaining"] == 0
    with pytest.raises(ValueError):
        audit.certify(rows, prices, "base", {**book, "without_best_week": 0.0})
