"""Synthetic evidence for fixed-window perpetual funding carry."""
import pytest

from scripts.research_daily_paper import DAY, HOUR
from scripts.research_meme_holdouts import TradeVolume
from scripts.research_meme_modes import Market
from scripts.research_perp_long_carry import funding_screen, gate_check, replay


START = 1_700_000_000 // HOUR * HOUR
END = START + 6 * HOUR


@pytest.fixture
def plan():
    return {
        "lookback_days": 30,
        "projection_multiplier": 3,
        "funding_hurdle_pct_leg": 2.60,
        "min_positive_funding_blocks": 2,
        "initial_usdt": 10_000,
        "cost_pct_per_side": {"spot": 0.10, "perp": 0.06},
        "allocation_per_pair_pct_nav": 20,
        "collateral_exit_fraction": 0.65,
        "opportunity_cost_apr_pct": 4,
        "minimum_quote_24h_usdt": 100_000,
        "maximum_hour_participation_pct": 1.0,
        "evaluation_utc": ["first", "second", "third"],
        "minimum_traded_windows": 3,
        "minimum_positive_windows": 3,
        "drawdown_cap_pct": 8,
        "minimum_adverse_collateral_fraction": 0.50,
    }


def settlement(seconds, rate, *, observed_seconds=None):
    observed = seconds if observed_seconds is None else observed_seconds
    return seconds * 1_000, observed * 1_000, rate


def test_funding_screen_uses_original_observation_time(plan):
    history = [
        settlement(START - 11 * DAY, 0.005),
        settlement(START - DAY, 0.003),
    ]
    before = funding_screen(history, START, plan)
    assert before["projection_pct"] == pytest.approx(2.40)
    assert before["positive_blocks"] == 2
    assert before["passes"] is False

    # The archive can round an observation just after the decision to its hourly boundary.
    future = settlement(START, 0.005, observed_seconds=START + 2)
    assert funding_screen([*history, future], START, plan) == before
    immediately_visible = settlement(START, 0.005)
    assert funding_screen([*history, immediately_visible], START, plan)["passes"] is True


def test_screen_requires_multiple_positive_blocks_and_strict_hurdle(plan):
    history = [
        settlement(START - 11 * DAY, 0.005),
        settlement(START - DAY, 0.005),
        settlement(START - 31 * DAY, 0.50),
    ]
    screened = funding_screen(history, START, plan)
    assert screened["projection_pct"] == pytest.approx(3)
    assert screened["blocks_pct"] == pytest.approx([0.5, 0.5, 0])
    assert screened["passes"] is True

    exact = {**plan, "funding_hurdle_pct_leg": screened["projection_pct"]}
    assert funding_screen(history, START, exact)["passes"] is False
    concentrated = funding_screen([settlement(START - DAY, 0.02)], START, plan)
    assert concentrated["projection_pct"] == pytest.approx(6)
    assert concentrated["positive_blocks"] == 1
    assert concentrated["passes"] is False


def test_replay_pairs_next_hour_fills_and_charges_actual_held_capital(plan):
    hours = range(START - 23 * HOUR, END + HOUR, HOUR)
    # The derivative reaches the close-based collateral floor at hour three.
    prices = {START + 3 * HOUR: 140, START + 4 * HOUR: 125}
    bars = {t: (prices.get(t, 100),) * 3 for t in hours}
    markets = {"BTC": Market(
        {kind: bars for kind in ("spot", "perp", "mark")},
        (
            settlement(START - 11 * DAY, 0.005),
            settlement(START - DAY, 0.005),
            settlement(START + HOUR, 0.01),
            settlement(START + 2 * HOUR, 0.001),
            settlement(START + 4 * HOUR, -0.0005),
            settlement(START + 5 * HOUR, 0.01),
        ),
    )}
    volumes = {("BTC", kind, t): TradeVolume(500_000, 100)
               for kind in ("spot", "perp") for t in hours}
    result = replay(markets, volumes, START, END, plan, "trailing_funding_carry", 0.05)
    fills = [row for row in result["ledger"] if row["event"] == "fill"]
    assert [(row["t"], row["instrument"], row["reason"]) for row in fills] == [
        (START + HOUR, "spot", "window_open"),
        (START + HOUR, "perp", "window_open"),
        (START + 4 * HOUR, "spot", "collateral_stop"),
        (START + 4 * HOUR, "perp", "collateral_stop"),
    ]
    spot_open, perp_open, spot_close, perp_close = fills
    units = spot_open["quantity"]
    assert units > 0
    assert [perp_open["quantity"], spot_close["quantity"], perp_close["quantity"]] == pytest.approx(
        [-units, -units, units]
    )
    funding_rows = [row for row in result["ledger"] if row["event"] == "funding"]
    assert [row["t_ms"] for row in funding_rows] == [
        (START + 2 * HOUR) * 1_000, (START + 4 * HOUR) * 1_000
    ]
    assert [row["flow_usdt"] for row in funding_rows] == pytest.approx(
        [units * 100 * 0.001, units * 125 * -0.0005]
    )
    collateral = units * (spot_open["execution"] + perp_open["execution"])
    assert collateral < 2_000  # The entry allocation also pays both entry fees.
    assert result["used_capital_usdt_hours"] == pytest.approx(collateral * 3)
    charge = collateral * 3 * 0.04 / (365 * 24)
    assert result["opportunity_charge_usdt"] == pytest.approx(charge)
    assert result["net_after_opportunity_usdt"] == pytest.approx(result["net_usdt"] - charge)
    assert result["audit"]["net_usdt"] == pytest.approx(result["net_usdt"])
    assert result["audit"]["funding_cashflows"] == 2


def covered(base):
    return {"status": "reconciled", "cases": {"trailing_funding_carry": {"base": base}}}


def test_gate_requires_coverage_activity_profit_and_risk_budget(plan):
    passed = {
        "fills": 4, "net_usdt": 5, "net_after_opportunity_usdt": 2,
        "verified_liquidity_proxy": True, "max_drawdown_pct": 8,
        "minimum_perp_initial_collateral_fraction": 0.50,
    }
    baseline = [covered(passed)] * 3
    assert gate_check(baseline, plan, "base")["passed"] is True
    assert gate_check(baseline[:2], plan, "base")["passed"] is False
    assert gate_check([*baseline[:2], {"status": "unverified"}], plan, "base")["passed"] is False
    cases = (
        {"fills": 0, "net_usdt": 0, "net_after_opportunity_usdt": 0},
        {"net_usdt": 0, "net_after_opportunity_usdt": -1},
        {"net_after_opportunity_usdt": -4},
        {"verified_liquidity_proxy": False},
        {"max_drawdown_pct": 8.01},
        {"minimum_perp_initial_collateral_fraction": 0.49},
    )
    for changes in cases:
        assert gate_check([*baseline[:2], covered({**passed, **changes})], plan, "base")["passed"] is False
