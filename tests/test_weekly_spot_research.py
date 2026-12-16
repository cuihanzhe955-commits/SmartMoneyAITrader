"""Synthetic contract tests for the offline weekly spot evaluator."""
from copy import deepcopy
from datetime import date, timedelta
from zipfile import ZipFile

import pytest

from scripts.research_weekly_spot import (
    Bar,
    audit_ledger,
    drawdown,
    load_plan,
    make_order,
    sha,
    simulate,
    verified_bars,
)


DAY = timedelta(days=1)
FIRST = date(2026, 1, 1)
END = FIRST + 15 * DAY
SYMBOL = "BTCUSDT"


@pytest.fixture
def plan():
    return {
        "assets": [SYMBOL],
        "initial_usdt": 10_000,
        "target_pct_per_asset": 4,
        "lag_days": 2,
        "rebalance_band_pct": 1,
        "decision_spacing_days": 7,
        "fee_bps": 10,
        "slip_bps": {"base": 5, "stress": 15},
        "min_daily_quote_usdt": 1_000_000,
        "max_participation_pct": 0.1,
    }


@pytest.fixture
def tape():
    return {
        SYMBOL: {
            FIRST + i * DAY: Bar(401 + i, 399 + i, 400 + i, 10_000_000, 1_000)
            for i in range(-90, 16)
        }
    }


def test_orders_use_only_d_minus_two_and_do_not_resize_at_fill(plan, tape):
    before = make_order(tape, plan, None, "rules", FIRST, 10_000, {SYMBOL: 0})
    assert before["as_of"] == (FIRST - 2 * DAY).isoformat()
    assert before["fill"] == (FIRST + DAY).isoformat()
    assert before["signals"][SYMBOL]["price_seen"] == 398
    assert before["signals"][SYMBOL]["quantity"] == pytest.approx(400 / 398)

    for day in (FIRST - DAY, FIRST, FIRST + DAY):
        tape[SYMBOL][day] = Bar(1_201, 1_199, 1_200, 10_000_000, 1_000)
    report = simulate(tape, plan, None, FIRST, END, "rules", "base")
    assert report["decisions"][0] == before
    opening_fill = report["ledger"][0]
    assert opening_fill["day"] == before["fill"]
    assert opening_fill["units"] == before["signals"][SYMBOL]["quantity"]
    assert opening_fill["reference"] == 1_200


@pytest.mark.parametrize(("scenario", "slippage"), [("base", .0005), ("stress", .0015)])
def test_closed_spot_cash_gross_and_costs_reconcile(plan, tape, scenario, slippage):
    result = simulate(tape, plan, None, FIRST, END, "rules", scenario)
    opening, closing = result["ledger"]
    qty = 400 / 398
    buy = 401 * (1 + slippage)
    sell = 415 * (1 - slippage)
    gross = qty * (415 - 401)
    fees = qty * (buy + sell) * .001
    slip_cost = qty * (415 + 401) * slippage
    assert result["fills"] == 2
    assert result["round_trips"] == 1
    assert opening["price"] == pytest.approx(buy)
    assert opening["units"] == pytest.approx(qty)
    assert closing["price"] == pytest.approx(sell)
    assert closing["units"] == pytest.approx(-qty)
    assert closing["day"] == END.isoformat()
    assert result["gross_usdt"] == pytest.approx(gross)
    assert result["fees_usdt"] == pytest.approx(fees)
    assert result["slippage_usdt"] == pytest.approx(slip_cost)
    assert result["net_usdt"] == pytest.approx(gross - fees - slip_cost)
    assert result["end_nav_usdt"] == pytest.approx(10_000 + gross - fees - slip_cost)


def test_audit_rejects_changed_fee_and_open_inventory(plan, tape):
    expected = simulate(tape, plan, None, FIRST, END, "rules", "base")
    ledger = deepcopy(expected["ledger"])
    ledger[0]["fee"] += .01
    with pytest.raises(ValueError, match="Ledger mismatch: fee"):
        audit_ledger(ledger, tape, 10_000, .001, .0005)
    with pytest.raises(ValueError, match="Open inventory"):
        audit_ledger(expected["ledger"][:-1], tape, 10_000, .001, .0005)


def test_intraday_drawdown_includes_high_before_low_conservative_bound(plan, tape):
    shock = FIRST + 2 * DAY
    tape[SYMBOL][shock] = Bar(1_200, 100, 402, 10_000_000, 1_000)
    result = simulate(tape, plan, None, FIRST, END, "rules", "base")
    opening = result["ledger"][0]
    peak = opening["cash"] + opening["units"] * 1_200
    trough = opening["cash"] + opening["units"] * 100
    bound = 100 * (1 - trough / peak)
    assert result["max_drawdown_pct"] == pytest.approx(bound)
    assert result["close_drawdown_pct"] < bound
    assert result["max_drawdown_pct"] == drawdown(
        [(row["high"], row["low"]) for row in result["equity"]], 10_000,
    )


def test_recorded_decisions_must_match_replay(plan, tape):
    expected = simulate(tape, plan, None, FIRST, END, "rules", "stress")
    observed = {order["decision"]: order for order in deepcopy(expected["decisions"])}
    assert simulate(tape, plan, None, FIRST, END, "rules", "stress", observed=observed) == expected

    observed[FIRST.isoformat()]["signals"][SYMBOL]["quantity"] *= 1.1
    with pytest.raises(ValueError, match="Archived decision differs from its pre-fill record"):
        simulate(tape, plan, None, FIRST, END, "rules", "stress", observed=observed)


def test_replay_rejects_fill_without_sufficient_market_volume(plan, tape):
    tape[SYMBOL][FIRST + DAY] = Bar(402, 400, 401, 500_000, 1_000)
    with pytest.raises(ValueError, match="Unverified simulated fill size"):
        simulate(tape, plan, None, FIRST, END, "rules", "base")


def _archive(root, period, days, units=1000):
    name = f"{SYMBOL}-1d-{period}"
    path = root / f"{name}.zip"
    span = 86_400 * units
    rows = []
    for day in days:
        opened = (day - date(1970, 1, 1)).days * span
        rows.append(f"{opened},100,102,98,101,10000,{opened + span - 1},1000000,5,0,0,0")
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{name}.csv", "\n".join(rows))
    checksum = sha(path.read_bytes())
    path.with_suffix(".zip.CHECKSUM").write_text(f"{checksum} *{path.name}\n", encoding="ascii")
    return path, checksum


@pytest.mark.parametrize("units", [1_000, 1_000_000])
def test_day_archive_validates_and_is_keyed_by_close(tmp_path, units):
    opened = date(2024, 2, 29)
    period = opened.isoformat()
    path, checksum = _archive(tmp_path, period, [opened], units)
    assert verified_bars(path, SYMBOL, period, checksum) == {
        date(2024, 3, 1): Bar(102, 98, 101, 1_000_000, 5),
    }
    path.with_suffix(".zip.CHECKSUM").write_text(f"{checksum} wrong.zip\n", encoding="ascii")
    with pytest.raises(ValueError, match="Wrong publisher checksum"):
        verified_bars(path, SYMBOL, period, checksum)
    path.write_bytes(path.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="Wrong archive or digest"):
        verified_bars(path, SYMBOL, period, checksum)


def test_monthly_leap_day_missing_or_duplicated_is_rejected(tmp_path):
    first = date(2024, 2, 1)
    period = "2024-02"
    incomplete = [first + i * DAY for i in range(28)]
    path, checksum = _archive(tmp_path, period, incomplete)
    with pytest.raises(ValueError, match="Missing daily observations"):
        verified_bars(path, SYMBOL, period, checksum)

    path, checksum = _archive(tmp_path, period, [*incomplete, first])
    with pytest.raises(ValueError, match="Duplicate or misplaced bar"):
        verified_bars(path, SYMBOL, period, checksum)


def test_frozen_plan_refuses_changes(tmp_path):
    path = tmp_path / "frozen-plan.json"
    path.write_text('{"lag_days": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen protocol mismatch"):
        load_plan(path)
