from decimal import Decimal

import pytest

from scripts.research_polymarket_maker import distinct_trades, fill_limit, reconcile, simulate_market, unwind


D = Decimal
START = 1_800_000_000
BASE = START * 1000
CONFIG = {
    "shares_per_token": "20", "max_combined_post_only_bid": ".97",
    "maker_fee": "0", "expected_taker_fee": ".05", "max_book_age_ms": 2000,
    "decision_after_open_ms": 30_000, "cancel_after_open_ms": 120_000,
}
CASE = {
    "entry_latency_ms": 1500, "cancel_latency_ms": 2000, "exit_latency_ms": 1500,
    "queue_multiplier": 1, "unwind_friction_bps": 10,
}


def trade(id, at, *, size="18", price=".44", side="Up", direct="SELL", delay=0):
    return {"identity": id, "event_ms": BASE + at, "receive_ms": BASE + at + delay,
            "side": side, "aggressor": direct, "size": size, "price": price}


def book(at, bid=".44", ask=".46", shares="10", lag=1):
    return {
        "valid": True, "tick_size": ".01", "event_us": (BASE + at - lag - 1) * 1000,
        "receive_us": (BASE + at - lag) * 1000,
        "bids": [[bid], [shares]], "asks": [[ask], ["100"]],
    }


def market():
    frames = {str(at): {"Up": book(at), "Down": book(at, ".51", ".53")}
              for at in (30_000, 31_500, 123_500)}
    return {
        "start": START, "settle_ms": BASE + 304_000, "status": "ok",
        "winner": "Up", "fee": ".05", "min_shares": 5, "frames": frames,
        "trades": [trade("up-1", 46_000, size="30"),
                   trade("down-1", 55_000, size="28", price=".51", side="Down")],
    }


def test_same_price_sell_volume_clears_queue_with_duplicates_removed():
    rows = [
        trade("early", 31_500),
        trade("future-receipt", 121_998, delay=3),
        trade("buy", 50_000, direct="BUY"),
        trade("below", 54_000, price=".43"),
        trade("other", 65_000, side="Down"),
        trade("opposite-price", 66_000, price=".47"),
        trade("one", 77_000, size="12"),
        trade("one", 77_000, size="12"),
        trade("two", 84_000, size="5"),
    ]
    info = fill_limit(distinct_trades(rows), "Up", D(".44"), D(20), D(10), BASE + 31_500, BASE + 122_000)
    assert info["shares"] == 7
    assert [row["trade_id"] for row in info["fills"]] == ["one", "two"]
    assert [row["shares"] for row in info["fills"]] == [2, 5]
    assert info["queue_remaining"] == 0


def test_conflicting_public_trade_id_rejected():
    with pytest.raises(ValueError, match="Conflicting evidence"):
        distinct_trades([trade("one", 77_000), trade("one", 77_000, size="30")])


def test_late_arrival_book_and_marketable_post_only_are_rejected():
    data = market()
    data["frames"]["31500"]["Up"] = book(31_500, ".42", ".44", lag=2200)
    assert simulate_market(data, CONFIG, CASE)["status"] == "unavailable_arrival_book"
    data["frames"]["31500"]["Up"] = book(31_500, ".42", ".44")
    assert simulate_market(data, CONFIG, CASE)["status"] == "post_only_would_cross"
    data["frames"]["31500"]["Up"] = book(31_500, ".42", ".45")
    assert simulate_market(data, CONFIG, CASE)["status"] == "no_observable_queue_at_limit"


def test_paired_and_below_minimum_residue_settle_with_cash_reconciliation():
    result = simulate_market(market(), CONFIG, CASE)
    assert result["pair_shares"] == 18
    assert result["peak_unmatched_shares"] == 20
    assert result["outcomes"]["Up"]["residual_at_cancel"] == 2
    assert result["outcomes"]["Up"]["unwind"]["unclosed"] == 2
    assert result["paired_net"] == D(".90")
    assert result["residual_net"] == D("1.12")
    assert result["net"] == D("2.02")
    summary = reconcile([result])
    assert summary["end_cash"] == D("1002.02")
    assert summary["min_free_cash"] == D(981)
    assert summary["cash_drawdown_pct"] == D("1.798")


def test_unwind_charges_taker_once_for_each_visible_part_and_leaves_remainder():
    orders = [(D(".50"), D(2)), (D(".48"), D(3))]
    result = unwind(orders, D(8), D(".05"), 10)
    assert result["sold"] == 5
    assert result["unclosed"] == 3
    assert result["fee"] == D(".06244")
    assert result["friction"] == D(".00244")
    assert result["cash"] == D("2.37512")


def test_cash_retry_never_creates_eligible_order_without_sufficient_funds():
    result = simulate_market(market(), CONFIG, CASE)
    with pytest.raises(ValueError, match="insufficient available funds"):
        reconcile([result], D(18))


def test_old_limit_at_wrong_current_tick_is_rejected():
    data = market()
    data["frames"]["31500"]["Up"]["tick_size"] = ".05"
    assert simulate_market(data, CONFIG, CASE)["status"] == "post_only_tick_unverified"
