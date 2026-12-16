"""Offline Polymarket paired post-only experiment driven only by distinct trades."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from scripts.research_polymarket_directional import visible
from scripts.research_polymarket_l2_replay import ONE, SIDES, ZERO


WINDOW_MS = 300_000


def D(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a market amount")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Non-finite market amount")
    return result


def snapshot(frames, side, opened_ms, offset, max_age):
    data = frames.get(str(offset), {}).get(side)
    if not data or not data.get("valid"):
        return None
    # JSON can represent exact decimals as strings or finite numbers.
    frame = {**data, "bids": [[D(v) for v in col] for col in data["bids"]],
             "asks": [[D(v) for v in col] for col in data["asks"]]}
    if frame["event_us"] > frame["receive_us"]:
        return None
    return visible(frame, (opened_ms + offset) * 1000, max_age)


def distinct_trades(rows):
    trades = {}
    for source in rows:
        row = {**source, "price": D(source["price"]), "size": D(source["size"])}
        identity = row["identity"]
        if (not isinstance(identity, str) or not identity or
            row["side"] not in SIDES or row["aggressor"] not in ("BUY", "SELL") or
            type(row["event_ms"]) is not int or type(row["receive_ms"]) is not int or
            not 0 < row["price"] < ONE or not row["size"] > ZERO):
            raise ValueError("Invalid public trade")
        if row["event_ms"] > row["receive_ms"]:
            raise ValueError("Public trade receive clock predates venue clock")
        if identity in trades and trades[identity] != row:
            raise ValueError("Conflicting evidence for a public trade ID")
        trades[identity] = row
    return sorted(trades.values(), key=lambda row: (row["event_ms"], row["receive_ms"], row["identity"]))


def fill_limit(trades, side, price, shares, ahead, arrival_ms, cancel_ms):
    """Reduce volume ahead only by matching at-price SELL prints on this token."""
    remaining = shares
    evidence = []
    for row in trades:
        if (row["side"] != side or row["aggressor"] != "SELL" or row["price"] != price or
            row["event_ms"] <= arrival_ms or row["receive_ms"] >= cancel_ms):
            continue
        cleared = min(ahead, row["size"])
        ahead -= cleared
        traded = min(remaining, row["size"] - cleared)
        if traded > ZERO:
            evidence.append({"trade_id": row["identity"], "shares": traded, "price": price,
                             "event_ms": row["event_ms"], "receive_ms": row["receive_ms"],
                             "gross": traded * price})
            remaining -= traded
        if remaining == ZERO:
            break
    return {"shares": shares - remaining, "fills": evidence, "queue_remaining": ahead}


def unwind(bids, available, fee_rate, friction_bps):
    pending = available
    levels = []
    for price, volume in bids:
        take = min(pending, volume)
        gross = take * price
        fee = take * fee_rate * price * (ONE - price)
        friction = gross * friction_bps / 10_000
        levels.append({"shares": take, "price": price, "gross": gross, "fee": fee,
                       "friction": friction, "net": gross - fee - friction})
        pending -= take
        if not pending:
            break
    return {"sold": available - pending, "unclosed": pending, "levels": levels,
            "fee": sum((row["fee"] for row in levels), ZERO),
            "friction": sum((row["friction"] for row in levels), ZERO),
            "cash": sum((row["net"] for row in levels), ZERO)}


def validate_clocks(protocol, scenario):
    values = [protocol["decision_after_open_ms"], protocol["cancel_after_open_ms"],
              scenario["entry_latency_ms"], scenario["cancel_latency_ms"], scenario["exit_latency_ms"],
              scenario["queue_multiplier"], scenario["unwind_friction_bps"], protocol["max_book_age_ms"]]
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("Expected nonnegative integer paper settings")
    decision, request = values[:2]
    arrival = decision + scenario["entry_latency_ms"]
    cancel = request + scenario["cancel_latency_ms"]
    exit_ = cancel + scenario["exit_latency_ms"]
    if not 0 <= decision < arrival < request < cancel < exit_ < WINDOW_MS:
        raise ValueError("Invalid within-market placement, cancellation or exit schedule")
    if not ZERO < D(protocol["max_combined_post_only_bid"]) < ONE:
        raise ValueError("Invalid paired price ceiling")
    if D(protocol["maker_fee"]) != ZERO or D(protocol["shares_per_token"]) <= ZERO:
        raise ValueError("This paper model requires a zero maker fee and a positive quote size")
    return decision, arrival, cancel, exit_


def simulate_market(row, protocol, scenario):
    if row["status"] != "ok":
        return {"start": row["start"], "status": row["status"]}
    opened_ms = row["start"] * 1000
    if row["winner"] not in SIDES or type(row["settle_ms"]) is not int or row["settle_ms"] < opened_ms + WINDOW_MS:
        raise ValueError("Unverified historical settlement")
    shares, fee, minimum = D(protocol["shares_per_token"]), D(row["fee"]), D(row["min_shares"])
    if not 0 < minimum <= shares or fee != D(protocol["expected_taker_fee"]):
        return {"start": row["start"], "status": "minimum_size_or_fee_unverified"}

    decision, arrival, cancel, exit_ = validate_clocks(protocol, scenario)
    quotes, depths = {}, {}
    base = {"start": row["start"], "settle_ms": row["settle_ms"], "winner": row["winner"]}
    for clock in (decision, arrival):
        for side in SIDES:
            book = snapshot(row["frames"], side, opened_ms, clock, protocol["max_book_age_ms"])
            if book is None:
                return base | {"status": "unavailable_decision_book" if clock == decision else
                               "unavailable_arrival_book"}
            bids, asks = book
            if clock == decision:
                quotes[side] = bids[0][0]
                continue
            price = quotes[side]
            if price >= asks[0][0]:
                return base | {"status": "post_only_would_cross"}
            matching_depth = dict(bids).get(price)
            if matching_depth is None:
                return base | {"status": "no_observable_queue_at_limit"}
            tick = row["frames"][str(clock)][side].get("tick_size")
            if tick is None or not ZERO < D(tick) < ONE or price % D(tick) != ZERO:
                return base | {"status": "post_only_tick_unverified"}
            depths[side] = matching_depth
        if clock == decision and sum(quotes.values()) > D(protocol["max_combined_post_only_bid"]):
            return base | {"status": "insufficient_pair_discount", "bids": quotes}

    trades = distinct_trades(row["trades"])
    executions = {
        side: fill_limit(trades, side, quotes[side], shares, depths[side] * scenario["queue_multiplier"],
                         opened_ms + arrival, opened_ms + cancel)
        for side in SIDES
    }
    paired = min(item["shares"] for item in executions.values())
    imbalances = sorted((fill["receive_ms"], fill["shares"] if side == "Up" else -fill["shares"])
                        for side, item in executions.items() for fill in item["fills"])
    imbalance = peak_unmatched = ZERO
    for _, batch in groupby(imbalances, key=lambda row: row[0]):
        imbalance += sum((delta for _, delta in batch), ZERO)
        peak_unmatched = max(peak_unmatched, abs(imbalance))
    buys = sum((item["shares"] * quotes[side] for side, item in executions.items()), ZERO)
    residual_value = residual_cost = proceeds = fees = friction = ZERO
    for side, item in executions.items():
        residual = item["shares"] - paired
        exit_depth = (snapshot(row["frames"], side, opened_ms, exit_, protocol["max_book_age_ms"])
                      if residual >= minimum else None)
        bids = exit_depth[0] if exit_depth is not None else ()
        sale = unwind(bids, residual, fee, scenario["unwind_friction_bps"])
        item.update(price=quotes[side], displayed_queue_ahead=depths[side],
                    modeled_queue_ahead=depths[side] * scenario["queue_multiplier"],
                    residual_at_cancel=residual, unwind=sale)
        residual_cost += residual * quotes[side]
        residual_value += sale["unclosed"] if side == row["winner"] else ZERO
        proceeds += sale["cash"]
        fees += sale["fee"]
        friction += sale["friction"]
    payout = paired + residual_value
    paired_net = paired * (ONE - sum(quotes.values()))
    residual_net = proceeds + residual_value - residual_cost
    net = payout + proceeds - buys
    if net != paired_net + residual_net:
        raise ValueError("Paired and stranded inventory do not reconcile")
    return base | {
        "status": "some_fill" if buys else "no_at_price_queue_fill",
        "entry_ms": opened_ms + arrival, "cancel_ms": opened_ms + cancel, "exit_ms": opened_ms + exit_,
        "pair_shares": paired, "peak_unmatched_shares": peak_unmatched,
        "maker_cost": buys, "unwind_cash": proceeds, "unwind_fee": fees,
        "unwind_friction": friction, "reserved": shares * sum(quotes.values()),
        "payout": payout, "paired_net": paired_net, "residual_net": residual_net, "net": net,
        "outcomes": executions,
    }


def reconcile(records, initial=Decimal(1000)):
    events = []
    total = paired_net = residual_net = ZERO
    for idx, row in enumerate(records):
        if "reserved" not in row:
            continue
        events.extend(((row["entry_ms"], 1, idx, row["reserved"]),
                       (row["cancel_ms"], 3, idx, row["reserved"] - row["maker_cost"]),
                       (row["exit_ms"], 4, idx, row["unwind_cash"]),
                       (row["settle_ms"], 0, idx, row["payout"])))
        for item in row["outcomes"].values():
            events.extend((fill["receive_ms"], 2, idx, fill["gross"]) for fill in item["fills"])
        total += row["net"]
        paired_net += row["paired_net"]
        residual_net += row["residual_net"]

    cash, free, peak, equity, equity_peak = (initial,) * 5
    reserves = {}
    cash_dd = equity_dd = ZERO
    min_free = initial
    for _, category, idx, money in sorted(events):
        if category == 1:
            reserves[idx] = money
            free -= money
        elif category == 2:
            reserves[idx] -= money
            cash -= money
        elif category == 3:
            if reserves.pop(idx) != money:
                raise ValueError("Unreconciled unused paper reservation")
            free += money
        else:
            cash += money
            free += money
            if category == 0:
                equity += records[idx]["net"]
        if free < ZERO or any(value < ZERO for value in reserves.values()):
            raise ValueError("Paper portfolio has insufficient available funds")
        if cash - sum(reserves.values(), ZERO) != free:
            raise ValueError("Available cash does not match the reservation ledger")
        min_free = min(min_free, free)
        peak = max(peak, cash)
        equity_peak = max(equity_peak, equity)
        cash_dd = max(cash_dd, (peak - cash) / peak)
        equity_dd = max(equity_dd, (equity_peak - equity) / equity_peak)
    if reserves or cash != equity or cash - initial != total or paired_net + residual_net != total:
        raise ValueError("Cash ledger did not reconcile to settled results")
    return {"net": total, "paired_net": paired_net, "residual_net": residual_net,
            "end_cash": cash, "cash_drawdown_pct": 100 * cash_dd, "min_free_cash": min_free,
            "settled_drawdown_pct": 100 * equity_dd}


def evaluate(lines, protocol):
    rows = [json.loads(line, parse_float=Decimal) for line in lines]
    if len(rows) != 288 or len({row["start"] for row in rows}) != 288:
        raise ValueError("Expected all 288 uniquely scheduled BTC five-minute opens")
    from datetime import datetime, timezone
    midnight = int(datetime.fromisoformat(protocol["cohort_utc"]).replace(tzinfo=timezone.utc).timestamp())
    if {row["start"] for row in rows} != set(range(midnight, midnight + 86400, 300)):
        raise ValueError("Expected the declared calendar day only")
    runs = {}
    for name, scenario in protocol["scenarios"].items():
        validate_clocks(protocol, scenario)
        records = [simulate_market(row, protocol, scenario) for row in sorted(rows, key=lambda row: row["start"])]
        filled = [row for row in records if row["status"] == "some_fill"]
        runs[name] = {
            "statuses": Counter(row["status"] for row in records),
            "paired_markets": sum(row["pair_shares"] > 0 for row in filled),
            "peak_unmatched_shares_per_market": max((row["peak_unmatched_shares"] for row in filled), default=ZERO),
            "unmatched_markets": sum(any(side["residual_at_cancel"] > 0
                                         for side in row["outcomes"].values()) for row in filled),
            "maker_fills": sum(len(side["fills"]) for row in filled for side in row["outcomes"].values()),
            "unwind_fills": sum(len(side["unwind"]["levels"]) for row in filled for side in row["outcomes"].values()),
            "unwind_fees": sum((row["unwind_fee"] for row in filled), ZERO),
            "unwind_friction": sum((row["unwind_friction"] for row in filled), ZERO),
            "ledger": reconcile(records), "records": records,
        }
    return {"cohort": protocol["cohort_utc"], "decision": "single_day_feasibility_only",
            "cash_baseline": {"net": 0, "drawdown": 0, "fills": 0}, "scenarios": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("projection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    source, raw = args.projection.read_bytes(), args.protocol.read_bytes()
    digest = sha256(source).hexdigest()
    if digest != args.sha256:
        raise ValueError("Historical projection SHA-256 mismatch")
    result = evaluate(source.decode("utf-8").splitlines(), json.loads(raw))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"input_sha256": digest, "protocol_sha256": sha256(raw).hexdigest(), **result},
                  out, indent=2, default=str, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
