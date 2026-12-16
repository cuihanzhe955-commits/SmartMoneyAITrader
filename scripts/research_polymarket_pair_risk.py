"""Compare independent and guarded paired paper entries on fixed offline checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from scripts.research_polymarket_l2_replay import (
    ONE, SIDES, WINDOW, ZERO, Market, Settings, encode, leg, load_markets,
)


CAPITAL = Decimal(1000)
ENTRY = Settings(Decimal(20), Decimal("0.52"), Decimal("0.07"), down_latency_ms=1500)
EXTRA = Decimal("0.001")
MIN_BUFFER = Decimal("0.20")
UNWIND_DELAY = timedelta(seconds=3)
MODES = ("independent", "paired_guard", "paired_guard_unwind")


def buy_cost(order):
    return order["gross"] * (ONE + EXTRA) + order["fee"]


def cost_of_prefix(order, shares):
    """Allocate matched shares to the best-priced fills on each leg."""
    cost = ZERO
    for level in order["levels"]:
        take = min(shares, level["filled_shares"])
        price = level["price"]
        cost += take * price * (ONE + EXTRA + ENTRY.fee_coefficient * (ONE - price))
        shares -= take
        if shares == ZERO:
            break
    return cost


def sell_residual(market, side, shares, arrival):
    result = {"outcome": side, "arrival": arrival, "snapshot": None, "sold": ZERO,
              "gross": ZERO, "fee": ZERO, "depth_cost": ZERO, "levels": []}
    token = market.tokens[side]
    index = bisect_right(token.times, arrival) - 1
    if arrival >= market.closes or index < 0:
        return result | {"reason": "no_open_market_book"}
    frame = token.frames[index]
    result["snapshot"] = frame.captured
    if arrival - frame.captured > timedelta(milliseconds=ENTRY.max_quote_age_ms):
        return result | {"reason": "stale_snapshot"}
    if frame.crossed or not frame.bids:
        return result | {"reason": "invalid_or_empty_bid"}
    remaining = shares
    best_bid = frame.bids[0][0]
    for price, available in frame.bids:
        take = min(remaining, available)
        gross = take * price
        fee = gross * ENTRY.fee_coefficient * (ONE - price)
        result["levels"].append({"price": price, "shares": take, "fee": fee})
        result["sold"] += take
        result["gross"] += gross
        result["fee"] += fee
        result["depth_cost"] += take * (best_bid - price)
        remaining -= take
        if not remaining:
            break
    return result | {"reason": "partial_depth" if remaining else "complete"}


def settlement_evidence(raw, markets):
    matches = {}
    for record in raw["matches"]:
        slug = record["slug"]
        if slug in matches:
            raise ValueError(f"Duplicate resolution evidence: {slug}")
        matches[slug] = record
    confirmed = {}
    for market in markets:
        record = matches[market.slug]
        winner = next(side for side, token in market.tokens.items() if token.wins)
        delay = record["collector_delay_after_end_ms"]
        if (record["direction"] != winner or record["winner_token_matches"] is not True
                or record["condition_matches"] is not True or type(delay) is not int or delay < 0):
            raise ValueError(f"Invalid resolution evidence: {market.slug}")
        confirmed[market.slug] = (market.closes + timedelta(milliseconds=delay), winner)
    return confirmed


def decision_at(market):
    return market.closes - WINDOW - timedelta(seconds=ENTRY.decision_seconds_before_open)


def market_result(market, resolution, mode, cash):
    decision = decision_at(market)
    resolved_at, winner = resolution
    record = {"market_slug": market.slug, "decision": decision, "resolution_observed_at": resolved_at}
    preview = tuple(leg(market, side, decision, 0, ENTRY) for side in SIDES)
    projected_cost = sum((buy_cost(order) for order in preview), ZERO)
    pair_available = all(order["status"] == "full" for order in preview)
    record["preview"] = {
        "market_snapshots": [order["snapshot"] for order in preview],
        "filled_shares": [order["filled_shares"] for order in preview],
        "cost_if_observed_orders_fill": projected_cost,
        "remaining_after_full_pair_cost": ENTRY.shares - projected_cost if pair_available else None,
    }
    if mode != "independent":
        if not pair_available:
            return record | {"status": "insufficient_pair_depth"}
        if ENTRY.shares - projected_cost < MIN_BUFFER:
            return record | {"status": "below_cost_buffer"}
    max_cost = 2 * ENTRY.shares * (ENTRY.price_cap * (ONE + EXTRA) + ENTRY.fee_coefficient / 4)
    if cash < max_cost:
        return record | {"status": "insufficient_cash"}

    orders = tuple(leg(market, side, decision, latency, ENTRY)
                   for side, latency in zip(SIDES, (ENTRY.up_latency_ms, ENTRY.down_latency_ms)))
    sizes = {order["outcome"]: order["filled_shares"] for order in orders}
    matched = min(sizes.values())
    unpaired = abs(sizes["Up"] - sizes["Down"])
    residual_side = max(sizes, key=sizes.get) if unpaired else None
    unwind = None
    if mode == "paired_guard_unwind" and residual_side:
        unwind = sell_residual(market, residual_side, unpaired, decision + UNWIND_DELAY)
    sold = unwind["sold"] if unwind else ZERO
    sell_gross = unwind["gross"] if unwind else ZERO
    sell_fee = unwind["fee"] if unwind else ZERO
    sell_net = sell_gross * (ONE - EXTRA) - sell_fee
    entry_cost = sum((buy_cost(order) for order in orders), ZERO)
    paired_cost = sum((cost_of_prefix(order, matched) for order in orders), ZERO)
    residual_payout = unpaired - sold if residual_side == winner else ZERO
    settlement_credit = matched + residual_payout
    paired_pnl = matched - paired_cost
    residual_pnl = residual_payout + sell_net - (entry_cost - paired_cost)
    net = settlement_credit + sell_net - entry_cost
    if paired_pnl + residual_pnl != net:
        raise ArithmeticError("Paired and residual P&L failed to reconcile")

    events = [{"at": order["arrival"], "cash_change": -buy_cost(order), "kind": "buy"}
              for order in orders if order["filled_shares"]]
    if sold:
        events.append({"at": unwind["arrival"], "cash_change": sell_net, "kind": "unwind"})
    if settlement_credit:
        events.append({"at": resolved_at, "cash_change": settlement_credit, "kind": "modeled_payout"})
    interim = unpaired
    if all(sizes.values()) and orders[0]["arrival"] != orders[1]["arrival"]:
        first = min(orders, key=lambda order: order["arrival"])
        interim = max(first["filled_shares"], unpaired)
    one_leg = sum(bool(size) for size in sizes.values()) == 1
    return record | {
        "status": "submitted", "orders": orders, "unwind": unwind, "events": events,
        "net": net, "fees": sum((order["fee"] for order in orders), sell_fee),
        "extra_slippage": (sum((order["gross"] for order in orders), sell_gross)) * EXTRA,
        "book_walk_cost_already_in_execution_prices": sum(
            (order["book_walk_cost"] for order in orders), unwind["depth_cost"] if unwind else ZERO),
        "paired_shares": matched, "paired_net": paired_pnl, "residual_net": residual_pnl,
        "unpaired_after_entry": unpaired, "unpaired_at_settlement": unpaired - sold,
        "peak_unpaired_before_unwind": interim,
        "one_leg_only": one_leg,
        "one_leg_net": residual_pnl if one_leg else ZERO,
        "negative_residual_net": min(residual_pnl, ZERO),
    }


def drawdown(changes):
    equity = peak = CAPITAL
    loss = percent = ZERO
    for _, delta in sorted(changes.items()):
        equity += delta
        peak = max(peak, equity)
        loss = max(loss, peak - equity)
        percent = max(percent, (peak - equity) * 100 / peak)
    return {"maximum_loss": loss, "maximum_percent": percent, "ending_equity": equity}


def totals(records):
    executed = [record for record in records if record["status"] == "submitted"]
    return {
        "markets": len(records), "statuses": dict(Counter(row["status"] for row in records)),
        "one_leg_markets": sum(row["one_leg_only"] for row in executed),
        "unpaired_at_settlement_markets": sum(bool(row["unpaired_at_settlement"]) for row in executed),
        "totals": {key: sum((m[key] for m in executed), ZERO) for key in (
            "net", "fees", "extra_slippage", "book_walk_cost_already_in_execution_prices",
            "paired_net", "residual_net", "one_leg_net", "negative_residual_net",
        )},
    }


def daily_report(records):
    payments = defaultdict(lambda: ZERO)
    settled = defaultdict(lambda: ZERO)
    for record in records:
        if record["status"] == "submitted":
            for event in record["events"]:
                payments[event["at"]] += event["cash_change"]
            settled[record["resolution_observed_at"]] += record["net"]
    return totals(records) | {
        "settled_equity_drawdown": drawdown(settled),
        "cash_floor_drawdown": drawdown(payments),
    }


def replay(markets: list[Market], confirmed: dict, mode: str):
    if mode not in MODES:
        raise ValueError("Unknown replay mode")
    payments = defaultdict(lambda: ZERO)
    settled = defaultdict(lambda: ZERO)
    records = []
    last_decision = None
    for market in sorted(markets, key=decision_at):
        decision = decision_at(market)
        if last_decision is not None and decision - last_decision <= UNWIND_DELAY:
            raise ValueError("Overlapping decision windows are unsupported by the cash model")
        last_decision = decision
        cash = CAPITAL + sum(value for time, value in payments.items() if time <= decision)
        row = market_result(market, confirmed[market.slug], mode, cash)
        records.append(row)
        if row["status"] != "submitted":
            continue
        for event in row["events"]:
            payments[event["at"]] += event["cash_change"]
        settled[row["resolution_observed_at"]] += row["net"]
    days = defaultdict(list)
    for row in records:
        opened = row["decision"] + timedelta(seconds=ENTRY.decision_seconds_before_open)
        days[opened.date().isoformat()].append(row)
    overall = totals(records)
    cash_floor = drawdown(payments)
    if cash_floor["ending_equity"] != CAPITAL + overall["totals"]["net"]:
        raise ArithmeticError("Cash and P&L failed to reconcile after all modeled payouts")
    return overall | {
        "settled_equity_drawdown": drawdown(settled), "cash_floor_drawdown": cash_floor,
        "by_open_date_utc": {day: daily_report(rows) for day, rows in sorted(days.items())}, "ledger": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_jsonl", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--resolution", type=Path, required=True)
    parser.add_argument("--exclude-market", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.snapshot_jsonl.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != args.sha256.lower():
                raise ValueError("Projected input SHA-256 mismatch")
            source.seek(0)
            markets, count = load_markets(line.decode("utf-8") for line in source)
        included = [market for market in markets if market.slug not in args.exclude_market]
        if not included:
            raise ValueError("No markets after exclusions")
        confirmation = args.resolution.read_bytes()
        settled = settlement_evidence(json.loads(confirmation), included)
        result = {
            "mode": "offline_research_only", "input_sha256": digest, "source_rows": count,
            "resolution_sha256": hashlib.sha256(confirmation).hexdigest(),
            "excluded_markets": args.exclude_market, "initial_capital": CAPITAL, "settings": asdict(ENTRY),
            "extra_execution_friction_rate": EXTRA, "minimum_pair_surplus": MIN_BUFFER,
            "unwind_delay_ms": 3000, "settlement": "model credits at archive outcome observation; no withdrawal timing",
            "drawdown": ("settled P&L and cash with open assets valued at zero; no marked-to-market NAV; "
                         "per-date drawdown rebases that date's trades to initial capital"),
            "trials": {mode: replay(included, settled, mode) for mode in MODES},
        }
        with args.output.open("x", encoding="utf-8") as target:
            json.dump(result, target, default=encode, indent=2)
            target.write("\n")
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
