from decimal import Decimal

import pytest

from scripts import research_polymarket_fee_receipts as fees


def word(value):
    return f"0x{value:064x}"


def log(index, event, indexed, words, address=fees.EXCHANGE):
    return {
        "address": address,
        "logIndex": hex(index),
        "topics": [event, *(word(value) for value in indexed)],
        "data": "0x" + "".join(word(value)[2:] for value in words),
        "removed": False,
    }


def receipt_bundle(side=0):
    token = 111 if side == 0 else 222
    making, taking = (5_000_000, 10_000_000) if side == 0 else (10_000_000, 5_000_000)
    order = [side, token, making, taking]
    transaction_hash = word(91)
    block = {"hash": word(92), "number": "0x55", "timestamp": hex(1787475900)}
    return {
        "chain_id": 137,
        "markets": [{
            "slug": "btc-updown-5m-1787475900",
            "condition_id": word(93),
            "tokens": {"Up": "111", "Down": "222"},
        }],
        "transactions": [{
            "transaction_hash": transaction_hash,
            "block": block,
            "receipt": {
                "transactionHash": transaction_hash,
                "status": "0x1",
                "blockHash": block["hash"],
                "blockNumber": block["number"],
                "logs": [
                    log(15, fees.ORDER_FILLED, [701, 71, 72], [*order, 25_000, 0, 0]),
                    log(16, fees.ORDER_FILLED, [702, 72, 73], [*order, 125_000, 0, 0]),
                    log(17, fees.ORDERS_MATCHED, [702, 72], order),
                    log(18, fees.TRANSFER, [73, 74], [150_000], fees.PUSD),
                    log(19, fees.FEE_CHARGED, [74], [150_000]),
                ],
            },
        }],
    }


@pytest.mark.parametrize(("side", "name", "outcome", "token"), [
    (0, "BUY", "Up", "111"),
    (1, "SELL", "Down", "222"),
])
def test_taker_fill_and_receipt_wide_charge_reconcile(side, name, outcome, token):
    bundle = receipt_bundle(side)
    bundle["transactions"][0]["receipt"]["logs"].reverse()

    report = fees.audit(bundle)

    assert report["transaction_count"] == report["matched_taker_order_count"] == 1
    [transaction] = report["transactions"]
    assert transaction["block_timestamp"] == "2026-08-23T09:05:00+00:00"
    assert transaction["receipt_all_fills_fee_micro_pusd"] == 150_000
    assert transaction["receipt_all_fee_charged_micro_pusd"] == 150_000
    assert transaction["receipt_fee_charges_match_pusd_transfers"] is True
    [fill] = transaction["matched_taker_orders"]
    assert (fill["side"], fill["outcome"], fill["token_id"]) == (name, outcome, token)
    assert fill["market_slug"] == "btc-updown-5m-1787475900"
    assert fill["condition_id"] == word(93)
    assert (fill["order_filled_log_index"], fill["orders_matched_log_index"]) == (16, 17)
    assert (fill["cash_micro_pusd"], fill["shares_micro"], fill["fee_micro_pusd"]) == (
        5_000_000, 10_000_000, 125_000
    )
    assert Decimal(fill["average_price"]) == Decimal("0.5")
    assert Decimal(fill["aggregate_implied_coefficient"]) == Decimal("0.05")


@pytest.mark.parametrize("mismatch", ["recipient", "total", "collateral"])
def test_fee_transfer_must_match_charge_and_all_fill_fees(mismatch):
    bundle = receipt_bundle()
    logs = bundle["transactions"][0]["receipt"]["logs"]
    if mismatch == "recipient":
        logs[3]["topics"][2] = word(75)
    elif mismatch == "total":
        logs[3]["data"] = logs[4]["data"] = word(125_000)
    else:
        logs[3]["address"] = "0x" + "ab" * 20

    [transaction] = fees.audit(bundle)["transactions"]

    assert transaction["receipt_fee_charges_match_pusd_transfers"] is False
    assert transaction["matched_taker_orders"][0]["fee_micro_pusd"] == 125_000


@pytest.mark.parametrize(("sender", "amount", "reconciles"), [
    (int(fees.EXCHANGE, 16), 150_000, True),
    (int(fees.EXCHANGE, 16), 149_999, False),
    (73, 150_000, False),
])
def test_sell_batch_fee_charges_reconcile_to_later_exchange_transfer(sender, amount, reconciles):
    bundle = receipt_bundle(side=1)
    logs = bundle["transactions"][0]["receipt"]["logs"]
    logs[:] = [
        log(13, fees.FEE_CHARGED, [74], [25_000]),
        log(14, fees.FEE_CHARGED, [74], [125_000]),
        *logs[:3],
        log(22, fees.TRANSFER, [sender, 74], [amount], fees.PUSD),
    ]

    [transaction] = fees.audit(bundle)["transactions"]

    assert transaction["receipt_all_fee_charged_micro_pusd"] == 150_000
    assert transaction["receipt_fee_charges_match_pusd_transfers"] is reconciles
    [fill] = transaction["matched_taker_orders"]
    assert (fill["side"], fill["fee_micro_pusd"]) == ("SELL", 125_000)


@pytest.mark.parametrize(("payer", "reconciles"), [(72, True), (73, False)])
def test_fees_sent_after_match_by_buy_order_owner(payer, reconciles):
    bundle = receipt_bundle()
    logs = bundle["transactions"][0]["receipt"]["logs"]
    logs[:] = [
        log(14, fees.FEE_CHARGED, [74], [150_000]),
        *logs[:3],
        log(22, fees.TRANSFER, [payer, 74], [150_000], fees.PUSD),
    ]

    [transaction] = fees.audit(bundle)["transactions"]

    assert transaction["receipt_fee_charges_match_pusd_transfers"] is reconciles


def test_orders_matched_rejects_missing_adjacent_fill():
    bundle = receipt_bundle()
    del bundle["transactions"][0]["receipt"]["logs"][1]

    with pytest.raises(ValueError, match="Missing adjacent taker OrderFilled"):
        fees.audit(bundle)


def test_orders_matched_rejects_different_order_hash_in_adjacent_fill():
    bundle = receipt_bundle()
    bundle["transactions"][0]["receipt"]["logs"][1]["topics"][1] = word(703)

    with pytest.raises(ValueError, match="OrdersMatched and taker OrderFilled disagree"):
        fees.audit(bundle)


@pytest.mark.parametrize(("field", "value"), [
    ("transactionHash", word(99)),
    ("blockHash", word(99)),
    ("blockNumber", "0x56"),
    ("status", "0x0"),
])
def test_unsuccessful_or_inconsistent_receipt_cannot_produce_fees(field, value):
    bundle = receipt_bundle()
    bundle["transactions"][0]["receipt"][field] = value

    with pytest.raises(ValueError, match="successful transaction and block"):
        fees.audit(bundle)


def test_other_chain_is_rejected():
    bundle = receipt_bundle()
    bundle["chain_id"] = 1

    with pytest.raises(ValueError, match="Polygon chain"):
        fees.audit(bundle)


def test_duplicate_log_index_is_rejected():
    bundle = receipt_bundle()
    logs = bundle["transactions"][0]["receipt"]["logs"]
    logs.append(logs[1].copy())

    with pytest.raises(ValueError, match="Duplicate receipt log index"):
        fees.audit(bundle)


def test_unmapped_token_never_counts_as_taker_even_when_fee_charge_reconciles():
    bundle = receipt_bundle()
    bundle["markets"][0]["tokens"] = {"Up": "333", "Down": "444"}

    report = fees.audit(bundle)

    assert report["matched_taker_order_count"] == 0
    [transaction] = report["transactions"]
    assert transaction["matched_taker_orders"] == []
    assert transaction["receipt_fee_charges_match_pusd_transfers"] is True
