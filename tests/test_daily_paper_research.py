import math

import pytest

from scripts import research_daily_paper as paper


def test_breakout_excludes_the_current_days_high_and_requires_a_closed_day():
    end = 52 * paper.DAY
    history = {ts: (101., 99., 100.) for ts in range(paper.HOUR, end + 1, paper.HOUR)}
    breakout_close = 51 * paper.DAY
    history[breakout_close] = (105., 99., 104.)
    signals = paper.closed_daily_signals({"BTC": history}, 0, end)
    assert breakout_close - paper.HOUR not in signals
    assert signals[breakout_close]["BTC"]["channel"] == (True, False)
    assert signals[end]["BTC"]["channel"] == (False, False)


def test_paper_execution_delays_fill_and_reconciles_all_costs():
    hour = paper.HOUR
    market = {symbol: {hour: (100., 100., 100.), 2 * hour: (90., 90., 90.),
                       3 * hour: (89., 89., 89.)} for symbol in paper.SYMBOLS}
    signals = {0: {"BTC": {"channel": (True, False)}, "ETH": {"channel": (False, False)}}}
    plan = {"each_period_starts_with_usdt": 1000, "fees_per_side_pct": 0.10,
            "initial_notional_per_symbol_pct_nav": 20, "protective_stop_from_fill_pct": 8}
    result = paper.replay(market, signals, 0, 3 * hour, "channel", plan, 0.05)
    buy, sell = result["ledger"]
    assert buy["side"] == "BUY" and buy["decision_ts"] == 0
    assert sell["side"] == "SELL" and sell["decision_ts"] == 2 * hour
    assert buy["price"] == pytest.approx(100.05)
    assert sell["price"] == pytest.approx(89 * (1 - 0.0005))
    assert sell["held"] == 2 * hour
    assert sell["reason"] == "每小时保护性止损"
    assert math.isclose(result["net_usdt"], result["gross_usdt"] - result["fees_usdt"] - result["slippage_usdt"])


def test_breadth_entry_requires_both_trends_and_exit_requires_both_to_weaken():
    end = 61 * paper.DAY
    market = {symbol: {} for symbol in paper.SYMBOLS}
    for ts in range(paper.HOUR, end + 1, paper.HOUR):
        day = (ts - 1) // paper.DAY
        for symbol, bars in market.items():
            price = 100 + day if symbol == "BTC" else 200 - day
            if day == 60:
                price = 134.9 if symbol == "BTC" else 129.5
            low = 120. if ts == end - 2 * paper.DAY else price - .1
            bars[ts] = (price + .1, low, price)
    signals = paper.closed_daily_signals(market, 0, end)
    btc = signals[end - paper.DAY]["BTC"]
    assert btc["filtered_channel"][0]
    assert not btc["breadth_entry"][0]
    assert not btc["breadth_exit"][1]
    assert all(not signals[end][symbol]["filtered_channel"][1] for symbol in paper.SYMBOLS)
    assert all(signals[end][symbol]["breadth_exit"][1] for symbol in paper.SYMBOLS)
