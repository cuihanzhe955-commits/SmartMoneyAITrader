import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from scripts import research_polymarket_pair_risk as risk


OPEN = datetime(2026, 8, 28, 16, 5, tzinfo=timezone.utc)
DECISION = OPEN - timedelta(seconds=45)


def market(*frames, opened=OPEN):
    decision = opened - timedelta(seconds=45)
    snapshots = []
    for side, offset, fields in frames:
        snapshots.append(json.dumps({
            "market_slug": f"btc-updown-5m-{int(opened.timestamp())}",
            "outcome": side,
            "token_id": str(2 * int(opened.timestamp()) + (side == "Down")),
            "is_winning_outcome": side == "Down",
            "market_end_at": (opened + timedelta(minutes=5)).isoformat(),
            "captured_at": (decision + timedelta(milliseconds=offset)).isoformat(),
            "bid_prices": [0.30],
            "bid_sizes": [20],
            "ask_prices": [0.40] if side == "Up" else [0.50],
            "ask_sizes": [20],
            "crossed": False,
            **fields,
        }))
    return risk.load_markets(snapshots)[0][0]


def resolved(sample):
    return sample.closes + timedelta(minutes=3), "Down"


def test_pair_guard_rejects_depth_unavailable_until_after_decision():
    sample = market(("Up", 0, {}), ("Down", 0, {"ask_sizes": [19]}), ("Down", 1, {}))

    guarded = risk.market_result(sample, resolved(sample), "paired_guard", risk.CAPITAL)
    independent = risk.market_result(sample, resolved(sample), "independent", risk.CAPITAL)

    assert guarded["status"] == "insufficient_pair_depth"
    assert guarded["preview"]["market_snapshots"] == [DECISION, DECISION]
    assert guarded["preview"]["filled_shares"] == [20, 19]
    assert guarded["preview"]["remaining_after_full_pair_cost"] is None
    assert independent["orders"][1]["status"] == "full"
    assert independent["orders"][1]["snapshot"] == DECISION + timedelta(milliseconds=1)


def test_pair_guard_accounts_for_level_walk_fees_and_extra_friction():
    sample = market(
        ("Up", 0, {"ask_prices": [0.46, 0.469], "ask_sizes": [10, 10]}),
        ("Down", 0, {"ask_prices": [0.49]}),
    )

    guarded = risk.market_result(sample, resolved(sample), "paired_guard", risk.CAPITAL)

    assert guarded["status"] == "below_cost_buffer"
    assert guarded["preview"]["filled_shares"] == [20, 20]
    assert guarded["preview"]["cost_if_observed_orders_fill"] == Decimal("19.8071573")
    assert guarded["preview"]["remaining_after_full_pair_cost"] == Decimal("0.1928427")
    # Depth and fees alone would leave more than the minimum buffer.
    assert Decimal(20) - Decimal("19.7880673") > risk.MIN_BUFFER


def test_delayed_leg_and_partial_unwind_reconcile_with_net_after_costs():
    sample = market(
        ("Up", 0, {}),
        ("Down", 0, {}),
        ("Down", 1500, {"ask_prices": [0.53]}),
        ("Down", 1501, {"ask_prices": [0.49]}),
        ("Up", 3000, {"bid_prices": [0.38, 0.35], "bid_sizes": [3, 2]}),
        ("Up", 3001, {"bid_prices": [0.39], "bid_sizes": [20]}),
    )

    held = risk.market_result(sample, resolved(sample), "paired_guard", risk.CAPITAL)
    unwound = risk.market_result(sample, resolved(sample), "paired_guard_unwind", risk.CAPITAL)

    assert held["status"] == unwound["status"] == "submitted"
    assert held["orders"] == unwound["orders"]
    assert unwound["orders"][1]["snapshot"] == DECISION + timedelta(milliseconds=1500)
    assert unwound["orders"][1]["reason"] == "price_cap"
    assert unwound["one_leg_only"]
    assert unwound["unpaired_after_entry"] == unwound["peak_unpaired_before_unwind"] == 20
    assert unwound["unpaired_at_settlement"] == 15
    exit_fill = unwound["unwind"]
    assert exit_fill["snapshot"] == exit_fill["arrival"] == DECISION + timedelta(seconds=3)
    assert exit_fill["reason"] == "partial_depth"
    assert exit_fill["sold"] == 5
    assert exit_fill["gross"] == Decimal("1.84")
    assert exit_fill["fee"] == Decimal("0.081326")
    assert unwound["book_walk_cost_already_in_execution_prices"] == Decimal("0.06")
    assert unwound["fees"] == Decimal("0.417326")
    assert unwound["extra_slippage"] == Decimal("0.00984")
    assert held["net"] == Decimal("-8.344")
    assert unwound["paired_net"] == 0
    assert unwound["residual_net"] == unwound["one_leg_net"] == unwound["net"] == Decimal("-6.587166")
    assert sum(event["cash_change"] for event in unwound["events"]) == unwound["net"]


def test_equal_share_pairs_and_partially_matched_residuals_have_separate_pnl():
    sample = market(("Up", 0, {}), ("Down", 0, {}), ("Down", 1500, {"ask_sizes": [5]}))

    result = risk.market_result(sample, resolved(sample), "paired_guard", risk.CAPITAL)

    assert result["paired_shares"] == 5
    assert result["paired_net"] == Decimal("0.324")
    assert result["residual_net"] == result["negative_residual_net"] == Decimal("-6.258")
    assert result["unpaired_at_settlement"] == 15
    assert result["net"] == Decimal("-5.934")
    assert not result["one_leg_only"]
    assert result["one_leg_net"] == 0


def test_payout_before_next_decision_and_cash_floor_drawdown_are_time_ordered(monkeypatch):
    monkeypatch.setattr(risk, "CAPITAL", Decimal(25))
    first = market(("Up", 0, {}), ("Down", 0, {}))
    second = market(("Up", 0, {}), ("Down", 0, {}), opened=OPEN + timedelta(minutes=10))
    confirmation = {
        first.slug: (first.closes + timedelta(minutes=6), "Down"),
        second.slug: resolved(second),
    }

    result = risk.replay([second, first], confirmation, "independent")
    paid_early = (risk.decision_at(second), "Down")
    affordable = risk.replay([second, first], confirmation | {first.slug: paid_early}, "independent")

    assert [entry["market_slug"] for entry in result["ledger"]] == [first.slug, second.slug]
    assert result["statuses"] == {"submitted": 1, "insufficient_cash": 1}
    assert result["totals"]["net"] == Decimal("1.296")
    assert result["settled_equity_drawdown"]["maximum_loss"] == 0
    assert result["cash_floor_drawdown"]["maximum_loss"] == Decimal("18.704")
    assert result["cash_floor_drawdown"]["maximum_percent"] == Decimal("74.816")
    assert result["settled_equity_drawdown"]["ending_equity"] == Decimal("26.296")
    assert result["cash_floor_drawdown"]["ending_equity"] == Decimal("26.296")
    assert affordable["statuses"] == {"submitted": 2}
