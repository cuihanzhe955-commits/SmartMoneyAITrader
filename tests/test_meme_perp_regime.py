from datetime import UTC, datetime

import pytest

from scripts.research_daily_paper import DAY, HOUR
from scripts.research_meme_perp_regime import (
    acceptance, broad_state, decompose, filter_short_entries, group_trades,
)


def test_uses_only_finished_days_and_distinguishes_broad_trends():
    close = 30 * DAY
    descending = {t: 150 - t / DAY for t in range(0, close + DAY + 1, DAY)}
    hedged = {t: 150 + t / DAY for t in descending}
    assert broad_state({"BTC": descending, "ETH": descending}, close + 23 * HOUR)["trend"] == "down"
    assert broad_state({"BTC": descending, "ETH": hedged}, close + 23 * HOUR)["trend"] == "mixed"
    result = broad_state({"BTC": descending, "ETH": descending}, close + 23 * HOUR)
    descending[close + DAY] = 500
    assert broad_state({"BTC": descending, "ETH": descending}, close + 23 * HOUR) == result


def test_short_filter_keeps_long_and_both_exits_identical():
    channels = {"DOGE": {DAY: (True, True, True, False), 2 * DAY: (False, True, False, True)}}
    regimes = {DAY: {"trend": "mixed"}, 2 * DAY: {"trend": "down"}}
    output = filter_short_entries(channels, DAY, 3 * DAY, regimes)
    assert output["DOGE"][DAY] == (True, False, True, False)
    assert output["DOGE"][2 * DAY] == channels["DOGE"][2 * DAY]


def test_decomposition_matches_short_price_funding_fee_and_exposure_proxy():
    start = 30 * DAY + HOUR
    end = start + 24 * HOUR
    rows = [
        {"event": "fill", "t": start, "symbol": "DOGE", "instrument": "perp",
         "quantity": -10, "reference": 1.50, "execution": 1.49, "fee": .15, "reason": "entry"},
        {"event": "funding", "symbol": "DOGE", "quantity": -10, "flow_usdt": .05},
        {"event": "fill", "t": end, "symbol": "DOGE", "instrument": "perp",
         "quantity": 10, "reference": 1.25, "execution": 1.26, "fee": .12, "reason": "exit"},
    ]
    report = {"ledger": rows, "fills": 2, "gross_price_usdt": 2.5, "funding_usdt": .05,
              "fees_usdt": .27, "slippage_usdt": .20, "net_usdt": 2.08}
    closes = {"BTC": {start: 100, end: 80}, "ETH": {start: 100, end: 90}}
    [trade] = decompose(report, closes, {30 * DAY: {"trend": "down", "volatility": "high"}})
    assert trade["side"] == "short"
    assert trade["entry_notional_usdt"] == 15
    assert trade["notional_hours_usdt"] == 360
    assert trade["broad_price_proxy_usdt"] == pytest.approx(2.25)
    assert trade["net_usdt"] == pytest.approx(2.08)
    bucket = group_trades([trade])["regime"]["down/high/short"]
    assert bucket["trades"] == 1 and bucket["low_count"]


def test_unavailable_or_insufficient_new_samples_cannot_pass():
    plan = {"drawdown_cap_pct": 8, "minimum_short_round_trips_per_window": 3,
            "minimum_distinct_short_entry_utc_days": 2}
    mark = {"status": "reconciled", "net_usdt": 5, "max_drawdown_pct": 6,
            "trades": [{"side": "short", "entry_s": 1640995200}]}
    cases = {"original": {"base": {**mark, "net_usdt": -1}, "stress": {**mark, "net_usdt": -1}},
             "short_filter": {"base": mark, "stress": mark}}
    assert acceptance([], plan)["status"] == "coverage_unverified"
    assert acceptance([{"cases": cases}], plan)["status"] == "sample_insufficient"
    assert acceptance([{"cases": cases}, {"cases": {}}], plan)["status"] == "coverage_unverified"
    cases["short_filter"]["stress"] = {**mark, "net_usdt": -2}
    assert acceptance([{"cases": cases}], plan)["status"] == "failed_frozen_economic_gate"
