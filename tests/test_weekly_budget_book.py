"""scripts.weekly_budget_book 离线合成测试。"""
from datetime import date
from types import SimpleNamespace
import pytest

from scripts import weekly_budget_book as book
from scripts.research_weekly_spot import DAY

START_DAY = date(2026, 1, 5)


def make_tape(specs, quote=2_000_000.0):
    """按 date + DAY 构造合成日线，覆盖至最后执行日。"""
    return {
        sym: {START_DAY + (i + 1) * DAY: SimpleNamespace(opening=o, high=h, low=l, close=c, quote=quote)
              for i, (o, h, l, c) in enumerate(rows)}
        for sym, rows in specs.items()
    }


def test_constant_price_cash_and_costs():
    tape = make_tape({"A": [(100.0, 100.0, 100.0, 100.0)] * 15})
    res = book.replay(tape, START_DAY, [{"A": 1000.0}, {"A": 1000.0}], (10, 5), mode="weekly")
    fee_r, slip_r = 10 / 10_000, 5 / 10_000
    exp_slip = 2 * 2 * 1000.0 * slip_r
    exp_fee = 2 * (1000.0 * (1 + slip_r) + 1000.0 * (1 - slip_r)) * fee_r
    exp_cash = book.START - exp_fee - exp_slip
    assert res["gross"] == pytest.approx(0.0)
    assert res["slippage"] == pytest.approx(exp_slip)
    assert res["fee"] == pytest.approx(exp_fee)
    assert res["net"] == pytest.approx(exp_cash - book.START)
    assert res["ledger"][-1]["cash"] == pytest.approx(exp_cash)
    assert (res["fills"], res["turnover"]) == (4, pytest.approx(4000.0))


def test_late_close_vs_open():
    rows = [(100.0, 100.0, 100.0, 100.0)] * 15
    rows[0] = (100.0, 100.0, 70.0, 100.0)
    rows[7] = (100.0, 120.0, 100.0, 120.0)
    rows[14] = (100.0, 150.0, 100.0, 150.0)
    tape = make_tape({"A": rows})
    targets = [{"A": 1000.0}, {"A": 1000.0}]
    open_book = book.replay(tape, START_DAY, targets, (0, 0), late=False)
    late_book = book.replay(tape, START_DAY, targets, (0, 0), late=True)
    assert open_book["net"] == pytest.approx(0.0)
    assert open_book["marks"][0]["low"] == pytest.approx(book.START - 300.0)
    assert [x["reference"] for x in open_book["ledger"]] == [100.0] * 4
    assert late_book["net"] == pytest.approx(450.0)
    assert late_book["marks"][0]["low"] == pytest.approx(book.START)
    assert [x["reference"] for x in late_book["ledger"]] == [100.0, 120.0, 120.0, 150.0]


def test_daily_weekly_and_net_modes():
    rows = [(100.0, 100.0, 100.0, 100.0)] * 15
    rows[1] = (125.0, 125.0, 125.0, 125.0)
    tape = make_tape({"A": rows})
    targets = [{"A": 1000.0}, {"A": 1000.0}]
    weekly = book.replay(tape, START_DAY, targets, (10, 0), mode="weekly")
    netted = book.replay(tape, START_DAY, targets, (10, 0), mode="net")
    daily = book.replay(tape, START_DAY, targets, (10, 0), mode="daily")
    assert (weekly["fills"], weekly["turnover"], weekly["net"]) == (4, pytest.approx(4000.0), pytest.approx(-4.0))
    assert (netted["fills"], netted["turnover"], netted["net"]) == (2, pytest.approx(2000.0), pytest.approx(-2.0))
    assert (daily["fills"], daily["turnover"], daily["gross"], daily["net"]) == (
        4, pytest.approx(2450.0), pytest.approx(50.0), pytest.approx(47.55))


def test_paired_deletion_dd_and_capital_mismatch():
    w0 = [(100.0 + 4 * k, 104.0 + 4 * k, 100.0 + 4 * k, 100.0 + 4 * k) for k in range(5)]
    a_rows = (w0 + [(120.0, 120.0, 120.0, 120.0)] * 9
              + [(132.0, 132.0, 132.0, 132.0)] * 7 + [(138.6, 138.6, 138.6, 138.6)])
    a_rows[9] = (120.0, 120.0, 102.0, 120.0)
    b_rows = ([(100.0, 100.0, 100.0, 100.0)] * 7 + [(130.0, 130.0, 130.0, 130.0)] * 7
              + [(104.0, 104.0, 104.0, 104.0)] * 7 + [(109.2, 109.2, 109.2, 109.2)])
    tape = make_tape({"A": a_rows, "B": b_rows})
    ai = book.replay(tape, START_DAY, [{"A": 1000.0, "B": 0.0}] * 3, (0, 0))
    half = book.replay(tape, START_DAY, [{"A": 0.0, "B": 1000.0}] * 3, (0, 0))
    out = book.paired(ai, half)
    assert out["top_ai"]["week"] == str(START_DAY)
    assert out["top_excess"]["week"] == str(START_DAY + 7 * DAY)
    assert out["top_ai"]["week"] != out["top_excess"]["week"]
    assert out["excess"] == pytest.approx(200.0)
    assert out["top_ai"]["ai"]["net"] == pytest.approx(150.0)
    assert out["top_ai"]["excess"] == pytest.approx(300.0)
    assert out["top_excess"]["excess"] == pytest.approx(-100.0)
    assert ai["dd"] == pytest.approx(100.0 * 150.0 / 10200.0)
    assert out["top_ai"]["ai"]["dd"] == pytest.approx(1.5)
    bad = book.replay(tape, START_DAY, [{"A": 900.0, "B": 0.0}] * 3, (0, 0))
    with pytest.raises(ValueError):
        book.paired(ai, bad)
    shifted = book.replay(tape, START_DAY + 7 * DAY, [{"A": 0.0, "B": 1000.0}] * 2, (0, 0))
    with pytest.raises(ValueError):
        book.paired(ai, shifted)


def test_notional_limit_rejected():
    tape = make_tape({"A": [(100.0, 100.0, 100.0, 100.0)] * 15}, quote=1_500_000.0)
    targets = [{"A": 1500.0}, {"A": 1500.0}]
    assert book.replay(tape, START_DAY, targets, (0, 0))["valid"] is True
    with pytest.raises(book.NoFill):
        book.replay(tape, START_DAY, targets, (0, 10))
