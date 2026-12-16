"""Receipt attribution using isolated, synthetic SQLite journals."""

import json
import sqlite3
from contextlib import closing
from decimal import Decimal

import pytest

from scripts.spot_demo_feedback_receipts import execution_evidence

BEGIN = 1_760_000_000_000
UNTIL = BEGIN + 300_000
INTENT_TIME = BEGIN + 10_000
OWNER = "demo.synthetic-receipt-owner"
EMPTY = {
    "intents": 0,
    "filled_orders": 0,
    "terminal_partial": 0,
    "pending_reconciliation": 0,
    "terminal_empty": 0,
    "matched_trades": 0,
    "after_window_trades": 0,
    "before_window_trades": 0,
    "unvalued_fees": 0,
    "observed_fee_bp": None,
    "billed_usdt_bp": None,
    "base_fee_equivalent_bp": None,
    "observed_slippage_bp": None,
}
FEE_FIELDS = ("observed_fee_bp", "billed_usdt_bp", "base_fee_equivalent_bp")


@pytest.fixture
def journal(tmp_path):
    with closing(sqlite3.connect(tmp_path / "simulated.sqlite3")) as db:
        db.executescript(
            """
            CREATE TABLE cycles (owner TEXT, started INTEGER, deadline INTEGER);
            CREATE TABLE intents (
                owner TEXT, sym TEXT, side TEXT, ts INTEGER,
                qty TEXT, px TEXT, status TEXT, evidence TEXT
            );
            """
        )
        yield db


def cycle(db, owner=OWNER, *, started=BEGIN, deadline=UNTIL + 1):
    db.execute("INSERT INTO cycles VALUES (?, ?, ?)", (owner, started, deadline))


def intent(
    db,
    evidence=None,
    *,
    owner=OWNER,
    symbol="BTCUSDT",
    side="BUY",
    ts=INTENT_TIME,
    qty="1",
    price="101",
    status="FILLED",
):
    raw = json.dumps(evidence) if evidence is not None else None
    db.execute(
        "INSERT INTO intents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (owner, symbol, side, ts, qty, price, status, raw),
    )


def trade(trade_id=81234561, *, ts=INTENT_TIME, qty="1", price="100", asset="USDT", commission="0.1"):
    return {
        "id": trade_id,
        "ts": ts,
        "qty": qty,
        "price": price,
        "quote": str(Decimal(qty) * Decimal(price)),
        "asset": asset,
        "commission": commission,
    }


def receipt(order_id, *trades, environment="spot_demo"):
    fees = {}
    for fill in trades:
        asset = fill["asset"]
        fees[asset] = fees.get(asset, Decimal(0)) + Decimal(fill["commission"])
    return {
        "environment": environment,
        "order": order_id,
        "trades": list(trades),
        "fees": {asset: str(amount) for asset, amount in fees.items()},
        "qty": str(sum(Decimal(fill["qty"]) for fill in trades)),
        "quote": str(sum(Decimal(fill["quote"]) for fill in trades)),
    }


def metrics(db, path):
    db.commit()
    return execution_evidence(path, BEGIN, UNTIL)


def assert_no_cost_attribution(result):
    assert all(result[field] is None for field in FEE_FIELDS)
    assert result["observed_slippage_bp"] is None


@pytest.mark.parametrize(
    "bad",
    [{}, {"order": "private"}, [], {"environment": "spot_demo", "order": 123, "trades": [None], "fees": {}}],
)
def test_malformed_record_cannot_expose_a_private_field(journal, tmp_path, bad):
    cycle(journal)
    intent(journal, bad)
    with pytest.raises(ValueError, match="不能验证") as exc:
        metrics(journal, tmp_path)
    assert "private" not in str(exc.value)


def test_empty_journal_has_no_verified_owner(journal, tmp_path):
    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)


def test_known_owner_with_no_intents_has_empty_metrics(journal, tmp_path):
    cycle(journal)
    cycle(journal, started=BEGIN + 1)
    assert metrics(journal, tmp_path) == EMPTY


def test_two_active_official_owners_cannot_be_attributed(journal, tmp_path):
    cycle(journal)
    cycle(journal, "demo.other-active-owner")
    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)


def test_counts_exact_window_boundaries_and_excludes_other_owners(journal, tmp_path):
    cycle(journal)
    cycle(journal, "demo.other-owner", started=BEGIN - 1, deadline=BEGIN)
    cycle(journal, "local_paper")
    intent(journal, receipt(1, trade(1, ts=BEGIN)), ts=BEGIN)
    intent(journal, receipt(2, trade(2, ts=UNTIL)), ts=UNTIL)
    excluded_evidence = {"should_not_be_read": True}
    intent(journal, excluded_evidence, owner="demo.other-owner")
    intent(journal, excluded_evidence, owner="local_paper")
    intent(journal, excluded_evidence, ts=BEGIN - 1)
    intent(journal, excluded_evidence, ts=UNTIL + 1)

    result = metrics(journal, tmp_path)

    assert result["intents"] == result["filled_orders"] == result["matched_trades"] == 2
    assert result["observed_fee_bp"] == pytest.approx(10)
    assert result["after_window_trades"] == 0
    assert result["before_window_trades"] == 0


def test_local_paper_is_not_an_official_owner_or_receipt_environment(journal, tmp_path):
    cycle(journal, "local_paper")
    intent(journal, receipt(1, trade(), environment="local_paper"), owner="local_paper")
    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)

    cycle(journal)
    intent(journal, receipt(2, trade(), environment="local_paper"))
    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)


def test_terminal_partial_empty_and_unknown_have_separate_counters(journal, tmp_path):
    cycle(journal)
    first_fill = trade(qty="0.4", commission="0.04")
    intent(journal, receipt(1, first_fill), status="CANCELED")
    intent(journal, receipt(2), status="REJECTED")
    intent(journal, status="PENDING")

    result = metrics(journal, tmp_path)

    assert result == {
        **EMPTY,
        "intents": 3,
        "terminal_partial": 1,
        "terminal_empty": 1,
        "pending_reconciliation": 1,
        "matched_trades": 1,
    }


def test_usdt_and_base_commission_are_equivalent_and_output_is_anonymous(journal, tmp_path):
    cycle(journal)
    intent(journal, receipt(91234561, trade(81234561)))
    only_usdt = metrics(journal, tmp_path)
    assert only_usdt["observed_fee_bp"] == only_usdt["billed_usdt_bp"] == pytest.approx(10)
    assert only_usdt["base_fee_equivalent_bp"] == 0

    base_fill = trade(81234562, asset="BTC", commission="0.001")
    intent(journal, receipt(91234562, base_fill), side="SELL", price="99")
    both = metrics(journal, tmp_path)

    assert both["filled_orders"] == both["matched_trades"] == 2
    assert both["observed_fee_bp"] == pytest.approx(10)
    assert both["billed_usdt_bp"] == both["base_fee_equivalent_bp"] == pytest.approx(5)
    # Both fills improve on their limits, which are not order-bound book prices.
    assert both["observed_slippage_bp"] is None
    assert both.keys() == EMPTY.keys()
    output = json.dumps(both)
    for private_value in (OWNER, "BTCUSDT", "spot_demo", "91234561", "91234562", "81234561", "81234562"):
        assert private_value not in output


def test_third_currency_prevents_attribution_even_with_known_usdt_commission(journal, tmp_path):
    cycle(journal)
    intent(journal, receipt(1, trade(1)))
    intent(journal, receipt(2, trade(2, asset="BNB", commission="0.001")))

    result = metrics(journal, tmp_path)

    assert result["matched_trades"] == 2
    assert result["unvalued_fees"] == 1
    assert_no_cost_attribution(result)


def test_late_trade_reconciles_receipt_but_blocks_window_cost_attribution(journal, tmp_path):
    cycle(journal)
    on_time = trade(1, ts=UNTIL, qty="0.6", commission="0.06")
    late = trade(2, ts=UNTIL + 1, qty="0.4", commission="0.04")
    intent(journal, receipt(1, on_time, late))

    result = metrics(journal, tmp_path)

    assert result["filled_orders"] == 1
    assert result["matched_trades"] == result["after_window_trades"] == 1
    assert_no_cost_attribution(result)


def test_early_trade_within_intent_clock_tolerance_is_outside_analysis_window(journal, tmp_path):
    cycle(journal)
    early = trade(1, ts=BEGIN - 1, qty="0.4", commission="0.04")
    on_time = trade(2, ts=BEGIN, qty="0.6", commission="0.06")
    intent(journal, receipt(1, early, on_time), ts=BEGIN + 1)

    result = metrics(journal, tmp_path)

    assert result["filled_orders"] == 1
    assert result["matched_trades"] == result["before_window_trades"] == 1
    assert result["after_window_trades"] == 0
    assert_no_cost_attribution(result)


@pytest.mark.parametrize("side, limit", [("BUY", "99.99"), ("SELL", "100.01")])
def test_receipt_fill_cannot_violate_intent_price_limit(journal, tmp_path, side, limit):
    cycle(journal)
    intent(journal, receipt(1, trade()), side=side, price=limit)
    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)


@pytest.mark.parametrize("mismatch", ["trade_quote", "receipt_quote", "fee_totals"])
def test_receipt_arithmetic_must_reconcile(journal, tmp_path, mismatch):
    cycle(journal)
    fill = trade()
    if mismatch == "trade_quote":
        fill["quote"] = "99.50"
    evidence = receipt(1, fill)
    if mismatch == "receipt_quote":
        evidence["quote"] = "99.50"
    if mismatch == "fee_totals":
        evidence["fees"]["USDT"] = "0.11"
    intent(journal, evidence)

    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)


@pytest.mark.parametrize("duplicate", ["order", "trade"])
def test_duplicate_ids_for_same_symbol_cannot_increase_evidence(journal, tmp_path, duplicate):
    cycle(journal)
    intent(journal, receipt(1, trade(1)))
    next_order = 1 if duplicate == "order" else 2
    next_trade = 1 if duplicate == "trade" else 2
    intent(journal, receipt(next_order, trade(next_trade)))

    with pytest.raises(ValueError, match="不能验证"):
        metrics(journal, tmp_path)


def test_ids_belong_to_each_market_symbol(journal, tmp_path):
    cycle(journal)
    intent(journal, receipt(1, trade(1)), symbol="BTCUSDT")
    intent(journal, receipt(1, trade(1)), symbol="ETHUSDT")

    result = metrics(journal, tmp_path)

    assert result["filled_orders"] == result["matched_trades"] == 2
    assert result["observed_fee_bp"] == pytest.approx(10)
