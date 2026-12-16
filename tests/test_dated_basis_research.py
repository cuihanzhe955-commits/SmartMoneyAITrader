"""Synthetic acceptance tests for the offline dated-futures paper replay."""
import pytest

from scripts.research_dated_basis import HOUR, clock, economic_checks, has_liquidity, replay
from scripts.research_meme_holdouts import TradeVolume
from scripts.research_meme_modes import Market


EXPIRY = "2025-03-28T08:00:00"


@pytest.fixture
def plan():
    return {
        "evaluation_expiry_utc": [EXPIRY],
        "eligibility_starts_days_before": 21,
        "last_entry_signal_days_before": 7,
        "mandatory_flat_hours_before_expiry": 24,
        "initial_usdt": 10_000,
        "allocation_per_pair_pct_nav": 20,
        "cost_pct_per_side": {"spot": 0.10, "perp": 0.06},
        "entry_basis_pct": 1.50,
        "exit_basis_pct": 0.20,
        "min_previous_24h_quote_each_leg_usdt": 100_000,
        "max_fill_to_fill_hour_quote_pct": 1,
        "max_drawdown_pct": 8,
        "min_derivative_collateral_fraction": 0.5,
        "minimum_traded_quarters": 1,
        "minimum_profitable_quarters": 1,
    }


@pytest.fixture
def tape(plan):
    start, _, end = clock(EXPIRY, plan)
    hours = range(start - 23 * HOUR, end + HOUR, HOUR)
    bars = {"spot": {t: (100, 100, 100) for t in hours},
            "perp": {t: (103, 103, 103) for t in hours},
            "mark": {t: (103, 103, 103) for t in hours}}
    volumes = {("BTC", kind, t): TradeVolume(500_000, 100)
               for kind in ("spot", "perp") for t in hours}
    return {"BTC": Market(bars, ())}, volumes


def set_price(tape, t, spot, future):
    bars = tape[0]["BTC"].bars
    for kind, price in (("spot", spot), ("perp", future), ("mark", future)):
        bars[kind][t] = (price, price, price)


def reconciled(result):
    return {"status": "reconciled", "cases": {"basis_trigger": {"base": result}}}


def test_convergence_reconciles_both_next_hour_pairs_and_costs(plan, tape):
    start, _, _ = clock(EXPIRY, plan)
    set_price(tape, start + HOUR, 105, 108.15)
    set_price(tape, start + 2 * HOUR, 110, 110.11)
    set_price(tape, start + 3 * HOUR, 112, 112.336)
    result = replay(*tape, EXPIRY, plan, "basis_trigger", 0.05)
    assert [(d["t"], d["direction"], d["fill_due"]) for d in result["decisions"]] == [
        (start, 1, start + HOUR),
        (start + 2 * HOUR, 0, start + 3 * HOUR),
    ]
    spot_in, short_in, spot_out, short_out = result["ledger"]
    assert [row["t"] for row in result["ledger"]] == [start + HOUR] * 2 + [start + 3 * HOUR] * 2
    assert [row["instrument"] for row in result["ledger"]] == ["spot", "perp", "spot", "perp"]
    expected_fills = [105 * 1.0005, 108.15 * 0.9995, 112 * 0.9995, 112.336 * 1.0005]
    assert [row["execution"] for row in result["ledger"]] == pytest.approx(expected_fills)
    spot_entry, short_entry, spot_exit, short_exit = expected_fills
    units = 2_000 / (spot_entry * 1.001 + short_entry * 1.0006)
    assert [row["quantity"] for row in (spot_in, short_in, spot_out, short_out)] == pytest.approx(
        [units, -units, -units, units]
    )
    expected_fees = units * ((spot_entry + spot_exit) * 0.001 + (short_entry + short_exit) * 0.0006)
    expected_slip = units * (105 + 108.15 + 112 + 112.336) * 0.0005
    expected_gross = units * ((108.15 - 105) - (112.336 - 112))
    assert result["fees_usdt"] == pytest.approx(expected_fees)
    assert result["slippage_usdt"] == pytest.approx(expected_slip)
    assert result["gross_price_usdt"] == pytest.approx(expected_gross)
    assert result["funding_usdt"] == result["audit"]["funding_cashflows"] == 0
    assert result["net_usdt"] == pytest.approx(expected_gross - expected_fees - expected_slip)
    assert result["audit"]["net_usdt"] == pytest.approx(result["net_usdt"])
    assert result["end_nav_usdt"] == pytest.approx(10_000 + result["net_usdt"])
    assert result["net_usdt"] > 0 and result["verified_liquidity_proxy"]


def test_liquidity_only_uses_completed_prior_24_hour_closes(plan, tape):
    start, _, _ = clock(EXPIRY, plan)
    market, volumes = tape
    for t in range(start - 23 * HOUR, start + HOUR, HOUR):
        volumes["BTC", "perp", t] = TradeVolume(0, 0)
    volumes["BTC", "perp", start - 24 * HOUR] = TradeVolume(1_000_000, 200)
    assert not has_liquidity(volumes, "BTC", ("spot", "perp"), start, 100_000)
    volumes["BTC", "perp", start - 23 * HOUR] = TradeVolume(100_000, 200)
    assert has_liquidity(volumes, "BTC", ("spot", "perp"), start, 100_000)
    volumes["BTC", "perp", start - 23 * HOUR] = TradeVolume(0, 0)
    result = replay(market, volumes, EXPIRY, plan, "basis_trigger", 0.05)
    assert result["decisions"][0]["t"] == start + HOUR
    assert result["ledger"][0]["t"] == start + 2 * HOUR


def test_open_pair_is_mandatorily_flattened_before_expiry(plan, tape):
    start, _, end = clock(EXPIRY, plan)
    result = replay(*tape, EXPIRY, plan, "basis_trigger", 0.05)
    assert [(d["t"], d["direction"]) for d in result["decisions"]] == [(start, 1), (end - HOUR, 0)]
    assert [row["t"] for row in result["ledger"]] == [start + HOUR] * 2 + [end] * 2
    assert result["equity"][-1]["open_positions"] == 0


def test_new_entry_is_excluded_after_last_signal_time(plan, tape):
    start, last_entry, _ = clock(EXPIRY, plan)
    for t in range(start, last_entry + HOUR, HOUR):
        set_price(tape, t, 100, 101)
    result = replay(*tape, EXPIRY, plan, "basis_trigger", 0.05)
    assert result["decisions"] == result["ledger"] == []
    assert result["net_usdt"] == 0


@pytest.mark.parametrize("quote,trades", [(50_000, 100), (500_000, 0)])
def test_insufficient_fill_hour_volume_fails_acceptance(plan, tape, quote, trades):
    start, _, _ = clock(EXPIRY, plan)
    set_price(tape, start + 2 * HOUR, 100, 100.1)
    set_price(tape, start + 3 * HOUR, 100, 100.1)
    tape[1]["BTC", "perp", start + HOUR] = TradeVolume(quote, trades)
    result = replay(*tape, EXPIRY, plan, "basis_trigger", 0.05)
    assert result["net_usdt"] > 0
    assert not result["verified_liquidity_proxy"]
    assert not economic_checks([reconciled(result)], plan, "base")["passed"]


def test_economic_checks_reject_missing_quarter_and_cash_only_profit(plan):
    profitable = {"net_usdt": 100, "fills": 4, "verified_liquidity_proxy": True,
                  "max_drawdown_pct": 0.1, "minimum_perp_initial_collateral_fraction": 0.8}
    assert economic_checks([reconciled(profitable)], plan, "base")["passed"]
    wider_plan = {**plan, "evaluation_expiry_utc": [EXPIRY, "2025-06-27T08:00:00"]}
    missing_quarter = {"status": "unverified", "reason": "Archive missing"}
    assert not economic_checks([reconciled(profitable), missing_quarter], wider_plan, "base")["passed"]
    assert not economic_checks([reconciled({**profitable, "fills": 0})], plan, "base")["passed"]
    assert not economic_checks([reconciled({**profitable, "net_usdt": 0})], plan, "base")["passed"]
    weak_collateral = {**profitable, "minimum_perp_initial_collateral_fraction": 0.49}
    assert not economic_checks([reconciled(weak_collateral)], plan, "base")["passed"]


def test_exact_basis_thresholds_are_inclusive(plan, tape):
    start, _, _ = clock(EXPIRY, plan)
    set_price(tape, start, 100, 101.5)
    set_price(tape, start + 2 * HOUR, 100, 100.2)
    result = replay(*tape, EXPIRY, plan, "basis_trigger", 0.05)
    assert [(d["t"], d["direction"]) for d in result["decisions"]] == [
        (start, 1),
        (start + 2 * HOUR, 0),
    ]
