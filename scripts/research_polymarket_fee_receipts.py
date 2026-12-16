"""Inspect historical Polygon CTF Exchange V2 receipts without network access."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


EXCHANGE = "0xe111180000d2663c0091e4f400237545b87b996b"
PUSD = "0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb"
# Keccak-256 of the event signatures defined by CTF Exchange V2.
ORDER_FILLED = "0xd543adfd945773f1a62f74f0ee55a5e3b9b1a28262980ba90b1a89f2ea84d8ee"
ORDERS_MATCHED = "0x174b3811690657c217184f89418266767c87e4805d09680c39fc9c031c0cab7c"
FEE_CHARGED = "0x55bb3cade9d43b798a4fe5ffdd05024b2d7870df53920673bfc7e68047cd0ab1"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
SCALE = Decimal(1_000_000)


def hex_value(value: str, size: int) -> str:
    if not isinstance(value, str) or not re.fullmatch(fr"0x[0-9a-fA-F]{{{2 * size}}}", value):
        raise ValueError(f"Expected a {size}-byte hex value")
    return value.lower()


def rpc_quantity(value: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"0x[0-9a-fA-F]+", value):
        raise ValueError("Expected a JSON-RPC hex quantity")
    return int(value, 16)


def decode_words(log: dict, topic_count: int, word_count: int) -> tuple[list[str], list[int]]:
    topics = log["topics"]
    if len(topics) != topic_count or log.get("removed", False) is not False:
        raise ValueError("Invalid event topic count or removed log")
    data = hex_value(log["data"], 32 * word_count)
    words = [int(data[i:i + 64], 16) for i in range(2, len(data), 64)]
    return [hex_value(topic, 32) for topic in topics], words


def market_tokens(markets: list[dict]) -> dict[int, tuple[str, str, str]]:
    tokens = {}
    slugs = set()
    for market in markets:
        slug = market["slug"]
        if not re.fullmatch(r"btc-updown-5m-[0-9]+", slug) or slug in slugs:
            raise ValueError("Expected unique BTC five-minute market slugs")
        slugs.add(slug)
        condition = hex_value(market["condition_id"], 32)
        mapping = market["tokens"]
        if mapping.keys() != {"Up", "Down"}:
            raise ValueError("Expected exactly Up and Down token IDs")
        for outcome, token in mapping.items():
            if not isinstance(token, str) or not re.fullmatch(r"[1-9][0-9]*", token):
                raise ValueError("Expected a positive decimal token ID")
            identity = int(token)
            if identity >= 2**256 or identity in tokens:
                raise ValueError("Invalid or ambiguous market token ID")
            tokens[identity] = (slug, condition, outcome)
    if not tokens:
        raise ValueError("No market token mappings")
    return tokens


def fee_coverage(receipt_logs: dict[int, dict]) -> tuple[int, int, bool]:
    fill_fee = 0
    charges: Counter[str] = Counter()
    charge_events = {}
    buy_fee_payers = set()
    for index, log in receipt_logs.items():
        if log["address"].lower() != EXCHANGE or not log["topics"]:
            continue
        signature = log["topics"][0].lower()
        if signature == ORDER_FILLED:
            topics, words = decode_words(log, 4, 7)
            fill_fee += words[4]
            if words[0] == 0 and words[4]:
                buy_fee_payers.add(topics[2])
        elif signature == FEE_CHARGED:
            topics, values = decode_words(log, 2, 1)
            charges[topics[1]] += values[0]
            charge_events[index] = (topics[1], values[0])

    transfers: Counter[str] = Counter()
    for index, log in receipt_logs.items():
        if (log["address"].lower() != PUSD or not log["topics"]
                or log["topics"][0].lower() != TRANSFER):
            continue
        topics, values = decode_words(log, 3, 1)
        recipient, units = topics[2], values[0]
        # The exchange or the fee-bearing BUY order owner can pay after the event.
        payer = topics[1]
        if recipient in charges and (payer[-40:] == EXCHANGE[2:] or payer in buy_fee_payers
                                     or charge_events.get(index + 1) == (recipient, units)):
            transfers[recipient] += units
    charge_fee = sum(charges.values())
    return fill_fee, charge_fee, bool(charge_fee and transfers == charges and fill_fee == charge_fee)


def audit_transaction(raw: dict, tokens: dict[int, tuple[str, str, str]]) -> dict:
    receipt = raw["receipt"]
    block = raw["block"]
    transaction_hash = hex_value(raw["transaction_hash"], 32)
    if (hex_value(receipt["transactionHash"], 32) != transaction_hash
            or rpc_quantity(receipt["status"]) != 1
            or hex_value(receipt["blockHash"], 32) != hex_value(block["hash"], 32)
            or rpc_quantity(receipt["blockNumber"]) != rpc_quantity(block["number"])):
        raise ValueError("Receipt does not match the requested successful transaction and block")
    timestamp = datetime.fromtimestamp(rpc_quantity(block["timestamp"]), tz=timezone.utc)
    raw_logs = receipt["logs"]
    logs = {rpc_quantity(log["logIndex"]): log for log in raw_logs}
    if len(logs) != len(raw_logs):
        raise ValueError("Duplicate receipt log index")
    rows = []
    for index, log in sorted(logs.items()):
        if (log["address"].lower() != EXCHANGE or not log["topics"]
                or log["topics"][0].lower() != ORDERS_MATCHED):
            continue
        match_topics, match = decode_words(log, 3, 4)
        if match[1] not in tokens:
            continue
        previous = logs.get(index - 1)
        if (not previous or previous["address"].lower() != EXCHANGE or not previous["topics"]
                or previous["topics"][0].lower() != ORDER_FILLED):
            raise ValueError("Missing adjacent taker OrderFilled for OrdersMatched")
        fill_topics, fill = decode_words(previous, 4, 7)
        if fill_topics[1:3] != match_topics[1:3] or fill[:4] != match:
            raise ValueError("OrdersMatched and taker OrderFilled disagree")
        slug, condition, outcome = tokens[match[1]]
        side, _, making, taking = match
        if side not in (0, 1) or not making or not taking:
            raise ValueError("Invalid taker side or amounts")
        cash, shares = (making, taking) if side == 0 else (taking, making)
        if cash > shares:
            raise ValueError("Implied execution price exceeds the binary payout")
        price = Decimal(cash) / shares
        curve_base = (Decimal(cash) / SCALE) * (1 - price)
        fee = Decimal(fill[4]) / SCALE
        rows.append({
            "market_slug": slug, "condition_id": condition, "outcome": outcome,
            "token_id": str(match[1]), "side": "BUY" if side == 0 else "SELL",
            "order_filled_log_index": index - 1, "orders_matched_log_index": index,
            "cash_micro_pusd": cash, "shares_micro": shares, "fee_micro_pusd": fill[4],
            "builder_code_present": bool(fill[5]),
            "average_price": str(price),
            "aggregate_implied_coefficient": str(fee / curve_base) if curve_base else None,
        })
    filled, charged, transfer_matched = fee_coverage(logs)
    return {
        "transaction_hash": transaction_hash, "block_timestamp": timestamp.isoformat(),
        "matched_taker_orders": rows, "receipt_all_fills_fee_micro_pusd": filled,
        "receipt_all_fee_charged_micro_pusd": charged,
        "receipt_fee_charges_match_pusd_transfers": transfer_matched,
    }


def audit(bundle: dict) -> dict:
    if bundle["chain_id"] != 137:
        raise ValueError("Only Polygon chain 137 is supported")
    tokens = market_tokens(bundle["markets"])
    transactions = [audit_transaction(raw, tokens) for raw in bundle["transactions"]]
    if not transactions or len({row["transaction_hash"] for row in transactions}) != len(transactions):
        raise ValueError("Missing or duplicate transactions")
    return {
        "scope": "historical CTF Exchange V2 taker receipt evidence; aggregate ratios are not fee schedules",
        "chain_id": 137, "ctf_exchange": EXCHANGE, "collateral": PUSD,
        "transaction_count": len(transactions),
        "matched_taker_order_count": sum(len(tx["matched_taker_orders"]) for tx in transactions),
        "transactions": transactions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Local market mappings, block headers and receipts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        source = args.bundle.read_bytes()
        result = audit(json.loads(source)) | {"input_sha256": hashlib.sha256(source).hexdigest()}
        with args.output.open("x", encoding="utf-8") as target:
            json.dump(result, target, indent=2)
            target.write("\n")
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
