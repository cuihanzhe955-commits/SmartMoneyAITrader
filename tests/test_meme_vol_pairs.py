"""Synthetic checks for conditional matching of the original Meme short trades."""
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from scripts.research_meme_vol_pairs import assess, match_trades


GATE = {
    "minimum_pairs": 5,
    "minimum_months": 3,
    "minimum_symbols": 3,
    "minimum_unique_decision_day_pairs": 5,
    "drawdown_flag_pct": 8,
}
HOUR = 3600


def utc(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def trade(month, day, vol, *, symbol="DOGE", side="short", trend="down", entry_hour=1,
          notional=100, net=1, market_proxy=0, hours=48):
    entry = utc(f"{month}-{day:02d}") + entry_hour * HOUR
    return {
        "month": month, "symbol": symbol, "side": side, "entry_s": entry,
        "exit_s": entry + hours * HOUR, "hours": hours,
        "entry_regime": {"trend": trend, "volatility": vol},
        "entry_notional_usdt": notional, "net_usdt": net,
        "broad_price_proxy_usdt": market_proxy, "gross_price_usdt": net + 0.2,
        "funding_usdt": -0.05, "fees_usdt": 0.1, "slippage_usdt": 0.05,
    }


def pair(month, symbol, normal_day, high_day, gap=3, adjusted_gap=2):
    return {
        "month": month, "symbol": symbol, "normal_s": utc(f"{month}-{normal_day:02d}") + HOUR,
        "high_s": utc(f"{month}-{high_day:02d}") + HOUR,
        "gap": gap, "adjusted_gap": adjusted_gap,
    }


def supported():
    return [
        pair("2025-05", "DOGE", 3, 10),
        pair("2025-05", "PEPE", 5, 12),
        pair("2025-06", "BONK", 2, 8),
        pair("2025-06", "DOGE", 12, 20),
        pair("2025-07", "PEPE", 4, 14),
        pair("2025-07", "BONK", 6, 16),
    ]


def verdict(base, stress=None, *, complete=True):
    if stress is None:
        stress = deepcopy(base)
    return assess({"base": base, "stress": stress}, GATE, complete)["verdict"]


@pytest.mark.parametrize("earlier", ["high", "normal"])
def test_fifo_pairs_earliest_waiting_opposite_volatility_once(earlier):
    opposite = "normal" if earlier == "high" else "high"
    first = trade("2025-05", 3, earlier, net=-30, hours=90)
    second = trade("2025-05", 4, earlier, net=40, hours=3)
    third = trade("2025-05", 5, opposite, net=23, hours=3)
    fourth = trade("2025-05", 6, opposite, net=-24, hours=90)
    extra = trade("2025-05", 7, opposite)
    rows = [fourth, extra, second, third, first]
    before = deepcopy(rows)

    matches = match_trades(rows)

    assert rows == before
    assert len(matches) == 2
    assert {(m[f"{earlier}_s"], m[f"{opposite}_s"]) for m in matches} == {
        (first["entry_s"], third["entry_s"]),
        (second["entry_s"], fourth["entry_s"]),
    }


def test_rejects_cross_month_cross_symbol_and_noneligible_directions():
    eligible = trade("2025-05", 3, "normal")
    rows = [
        eligible,
        trade("2025-06", 4, "high"),
        trade("2025-05", 5, "high", symbol="PEPE"),
        trade("2025-05", 6, "high", trend="mixed"),
        trade("2025-05", 7, "high", trend="up"),
        trade("2025-05", 8, "high", side="long"),
    ]
    assert match_trades(rows) == []


def test_scales_each_signed_net_and_market_proxy_by_its_own_notional():
    normal = trade("2025-05", 3, "normal", net=6, market_proxy=4, notional=200)
    high = trade("2025-05", 4, "high", net=-0.5, market_proxy=-2, notional=50)
    result, = match_trades([normal, high])
    assert result["month"] == "2025-05"
    assert result["symbol"] == "DOGE"
    assert result["gap"] == pytest.approx(4)
    assert result["adjusted_gap"] == pytest.approx(-2)


def test_sustained_positive_after_cost_and_adjusted_results_pass():
    assert verdict(supported()) == "REPEATED"


@pytest.mark.parametrize("case", ["empty", "too_few", "months", "symbols", "shared_days", "incomplete"])
def test_thin_or_incomplete_coverage_is_unverified(case):
    rows = supported()
    if case == "empty":
        rows = []
    elif case == "too_few":
        rows = rows[:4]
    elif case == "months":
        rows = [pair("2025-05", row["symbol"], i + 1, i + 11) for i, row in enumerate(rows)]
    elif case == "symbols":
        rows = [dict(row, symbol="DOGE") for row in rows]
    elif case == "shared_days":
        rows = [
            pair(month, symbol, 4, 7)
            for month in ("2025-05", "2025-06", "2025-07")
            for symbol in ("DOGE", "PEPE", "BONK")
        ]
    assert verdict(rows, complete=case != "incomplete") == "UNVERIFIED"


def test_matching_identity_must_agree_between_cost_assumptions():
    base = supported()
    stress = deepcopy(base)
    stress[-1]["high_s"] += HOUR
    assert verdict(base, stress) == "UNVERIFIED"


@pytest.mark.parametrize("key", ["gap", "adjusted_gap"])
def test_both_cost_scenarios_need_both_positive_gaps(key):
    base = supported()
    stress = [dict(row, **{key: -0.01}) for row in base]
    assert verdict(base, stress) == "NOT_REPEATED"


@pytest.mark.parametrize("cluster", ["pair", "month", "symbol"])
def test_positive_average_must_survive_excluding_a_single_contributor(cluster):
    rows = supported()
    for i, row in enumerate(rows):
        important = (
            (cluster == "pair" and i == 0)
            or (cluster == "month" and row["month"] == "2025-05")
            or (cluster == "symbol" and row["symbol"] == "DOGE")
        )
        row["gap"] = row["adjusted_gap"] = 10 if important else -1
    assert sum(row["gap"] for row in rows) > 0
    if cluster != "pair":
        assert sum(row["gap"] for row in rows) - max(row["gap"] for row in rows) > 0
    assert verdict(rows) == "NOT_REPEATED"
