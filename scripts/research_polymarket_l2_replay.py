"""Replay two independent, capped paper buys per historical BTC five-minute market."""
from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path


SIDES = ("Up", "Down")
FILL_MODES = ("fak", "fok")
ZERO = Decimal(0)
ONE = Decimal(1)
WINDOW = timedelta(minutes=5)


def utc_timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Expected an ISO timestamp")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Expected a timestamp with a time zone")
    return stamp.astimezone(timezone.utc)


def amount(value: Decimal | int) -> Decimal:
    if type(value) not in (Decimal, int):
        raise ValueError("Expected a decimal number")
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError("Expected a finite number")
    return result


def ladder(prices: list, sizes: list, *, ascending: bool) -> tuple:
    if not isinstance(prices, list) or not isinstance(sizes, list) or len(prices) != len(sizes):
        raise ValueError("Invalid price and size arrays")
    levels = tuple((amount(price), amount(size)) for price, size in zip(prices, sizes))
    if any(not (ZERO < price < ONE and size > ZERO) for price, size in levels):
        raise ValueError("Invalid price or size in ladder")
    keys = [price for price, _ in levels]
    if keys != sorted(set(keys), reverse=not ascending):
        raise ValueError("Unsorted or duplicate prices in ladder")
    return levels


@dataclass(frozen=True)
class Book:
    captured: datetime
    bids: tuple
    asks: tuple
    crossed: bool


@dataclass(frozen=True)
class Token:
    identity: str
    wins: bool
    times: tuple
    frames: tuple


@dataclass(frozen=True)
class Market:
    slug: str
    closes: datetime
    tokens: dict[str, Token]


@dataclass(frozen=True)
class Settings:
    shares: Decimal
    price_cap: Decimal
    fee_coefficient: Decimal
    decision_seconds_before_open: int = 45
    up_latency_ms: int = 0
    down_latency_ms: int = 0
    max_quote_age_ms: int = 2000
    fill_mode: str = "fak"

    def __post_init__(self):
        if not (amount(self.shares) > ZERO and ZERO < amount(self.price_cap) <= ONE
                and ZERO <= amount(self.fee_coefficient) <= ONE):
            raise ValueError("Invalid shares, price cap or fee coefficient")
        offsets = (self.up_latency_ms, self.down_latency_ms, self.max_quote_age_ms)
        if any(type(x) is not int or x < 0 for x in offsets):
            raise ValueError("Latency and maximum quote age must be nonnegative integers")
        if type(self.decision_seconds_before_open) is not int or self.decision_seconds_before_open < 0:
            raise ValueError("Decision offset must be a nonnegative number of seconds")
        if self.fill_mode not in FILL_MODES:
            raise ValueError("Unsupported fill mode")


def load_markets(lines) -> tuple[list[Market], int]:
    streams = defaultdict(list)
    identities = {}
    closes = {}
    row_count = 0
    for line_number, line in enumerate(lines, 1):
        try:
            row = json.loads(line, parse_float=Decimal)
            slug, side, token = row["market_slug"], row["outcome"], row["token_id"]
            wins, crossed = row["is_winning_outcome"], row["crossed"]
            close = utc_timestamp(row["market_end_at"])
            captured = utc_timestamp(row["captured_at"])
            if not isinstance(slug, str) or not slug.startswith("btc-updown-5m-"):
                raise ValueError("Expected a BTC five-minute market slug")
            opened = datetime.fromtimestamp(int(slug.rsplit("-", 1)[1]), tz=timezone.utc)
            if close - opened != WINDOW or closes.setdefault(slug, close) != close:
                raise ValueError("Inconsistent market window")
            if side not in SIDES or not isinstance(token, str) or not token.strip():
                raise ValueError("Invalid outcome or token")
            if type(wins) is not bool or type(crossed) is not bool:
                raise ValueError("Invalid winner or crossed flag")
            key = slug, side
            if identities.setdefault(key, (token, wins)) != (token, wins):
                raise ValueError("Conflicting token identity or outcome label")
            bids = ladder(row["bid_prices"], row["bid_sizes"], ascending=False)
            asks = ladder(row["ask_prices"], row["ask_sizes"], ascending=True)
            crossed = crossed or bool(bids and asks and bids[0][0] >= asks[0][0])
            streams[key].append(Book(captured, bids, asks, crossed))
        except (KeyError, TypeError, ValueError, OverflowError, OSError) as error:
            raise ValueError(f"Invalid snapshot on line {line_number}: {error}") from error
        row_count += 1

    markets = []
    for slug, close in sorted(closes.items(), key=lambda entry: (entry[1], entry[0])):
        tokens = {}
        for side in SIDES:
            key = slug, side
            if key not in streams:
                raise ValueError(f"Missing token stream: {slug} {side}")
            frames = tuple(sorted(streams[key], key=lambda frame: frame.captured))
            times = tuple(frame.captured for frame in frames)
            if len(times) != len(set(times)):
                raise ValueError(f"Duplicate token snapshot: {slug} {side}")
            identity, wins = identities[key]
            tokens[side] = Token(identity, wins, times, frames)
        up, down = (tokens[side] for side in SIDES)
        if up.identity == down.identity or up.wins == down.wins:
            raise ValueError(f"Expected distinct tokens and one winning label: {slug}")
        markets.append(Market(slug, close, tokens))
    if not markets:
        raise ValueError("No market snapshots")
    return markets, row_count


def leg(market: Market, side: str, decision: datetime, latency_ms: int, settings: Settings) -> dict:
    token = market.tokens[side]
    arrival = decision + timedelta(milliseconds=latency_ms)
    report = {
        "outcome": side, "token_id": token.identity, "latency_ms": latency_ms,
        "arrival": arrival, "snapshot": None, "quote_age_ms": None,
        "status": "no_fill", "requested_shares": settings.shares, "filled_shares": ZERO,
        "unfilled_shares": settings.shares, "best_ask": None, "levels": [],
        "gross": ZERO, "fee": ZERO, "book_walk_cost": ZERO, "cash_change": ZERO,
    }
    if arrival >= market.closes:
        return report | {"reason": "closed"}
    index = bisect_right(token.times, arrival) - 1
    if index < 0:
        return report | {"reason": "no_prior_snapshot"}
    book = token.frames[index]
    age = arrival - book.captured
    report.update(snapshot=book.captured, quote_age_ms=age / timedelta(milliseconds=1))
    if age > timedelta(milliseconds=settings.max_quote_age_ms):
        return report | {"reason": "stale_snapshot"}
    if book.crossed:
        return report | {"reason": "crossed_snapshot"}
    if not book.asks:
        return report | {"reason": "empty_asks"}

    best_ask = book.asks[0][0]
    remaining = settings.shares
    levels = []
    reason = "remaining_depth_exhausted"
    for price, available in book.asks:
        if price > settings.price_cap:
            reason = "price_cap"
            break
        take = min(remaining, available)
        gross = take * price
        fee = gross * settings.fee_coefficient * (ONE - price)
        levels.append({"price": price, "visible_shares": available, "filled_shares": take,
                       "gross": gross, "fee": fee, "book_walk_cost": take * (price - best_ask)})
        remaining -= take
        if remaining == ZERO:
            reason = "complete"
            break
    filled = settings.shares - remaining
    if settings.fill_mode == "fok" and filled and remaining:
        return report | {
            "reason": "fok_requires_full_size",
            "best_ask": best_ask,
            "fillable_shares_before_kill": filled,
            "depth_limit_reason": reason,
        }
    gross = sum((level["gross"] for level in levels), ZERO)
    fee = sum((level["fee"] for level in levels), ZERO)
    status = "full" if remaining == ZERO else "partial" if filled else "no_fill"
    return report | {
        "status": status, "reason": reason, "filled_shares": filled, "unfilled_shares": remaining,
        "gross": gross, "fee": fee, "cash_change": -(gross + fee),
        "best_ask": best_ask, "levels": levels,
        "book_walk_cost": sum((level["book_walk_cost"] for level in levels), ZERO),
    }


def replay_market(market: Market, settings: Settings) -> dict:
    decision = market.closes - WINDOW - timedelta(seconds=settings.decision_seconds_before_open)
    up = leg(market, "Up", decision, settings.up_latency_ms, settings)
    down = leg(market, "Down", decision, settings.down_latency_ms, settings)
    orders = (up, down)
    winning_side = next(side for side, token in market.tokens.items() if token.wins)

    events = []
    cash = ZERO
    held = dict.fromkeys(SIDES, ZERO)
    for arrival in sorted({order["arrival"] for order in orders}):
        batch = [order for order in orders if order["arrival"] == arrival and order["filled_shares"]]
        if not batch:
            continue
        change = sum((order["cash_change"] for order in batch), ZERO)
        cash += change
        for order in batch:
            held[order["outcome"]] += order["filled_shares"]
        events.append({"arrival": arrival, "outcomes": [order["outcome"] for order in batch],
                       "cash_change": change, "cash_delta_to_date": cash, "shares": held.copy(),
                       "net_up_shares": held["Up"] - held["Down"]})
    peak_unpaired = max((abs(event["net_up_shares"]) for event in events), default=ZERO)
    paired = min(held.values())
    residual = held["Up"] - held["Down"]
    payout = held[winning_side]
    gross = up["gross"] + down["gross"]
    fee = up["fee"] + down["fee"]
    return {
        "market_slug": market.slug, "market_close": market.closes, "decision": decision,
        "legs": orders, "cash_events": events,
        "gross": gross, "fee": fee, "book_walk_cost": up["book_walk_cost"] + down["book_walk_cost"],
        "cash_before_outcome": cash, "matched_shares": paired, "terminal_net_up_shares": residual,
        "peak_unpaired_shares": peak_unpaired, "settlement_label": winning_side,
        "settlement_credit": payout, "matched_payout": paired, "unpaired_payout": payout - paired,
        "net": cash + payout,
    }


def summarize(markets: list[Market], row_count: int, settings: Settings) -> dict:
    ledger = [replay_market(market, settings) for market in markets]
    return {
        "mode": "offline_historical_paper",
        "input_rows": row_count,
        "market_count": len(ledger),
        "settings": asdict(settings),
        "settlement_source": "historical dataset labels; exact redemption time unavailable",
        "fee_model": "assumed exponent-1 fee per fill level; no native rounding verified",
        "scope": "independent market ledgers; no reinvestment, maker queue, fill or profit validation",
        "leg_statuses": dict(Counter(order["status"] for market in ledger for order in market["legs"])),
        "leg_reasons": dict(Counter(order["reason"] for market in ledger for order in market["legs"])),
        "single_leg_markets": sum(sum(bool(order["filled_shares"]) for order in market["legs"]) == 1
                                  for market in ledger),
        "terminal_unpaired_markets": sum(bool(market["terminal_net_up_shares"]) for market in ledger),
        "peak_unpaired_markets": sum(bool(market["peak_unpaired_shares"]) for market in ledger),
        "totals": {key: sum((market[key] for market in ledger), ZERO)
                   for key in ("gross", "fee", "book_walk_cost", "settlement_credit", "net")},
        "markets": ledger,
    }


def encode(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"Unsupported report value: {type(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_jsonl", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Expected hash of projected JSONL")
    parser.add_argument("--shares", required=True, type=Decimal)
    parser.add_argument("--price-cap", required=True, type=Decimal)
    parser.add_argument("--fee-coefficient", required=True, type=Decimal)
    parser.add_argument("--decision-seconds-before-open", type=int, default=45)
    parser.add_argument("--up-latency-ms", type=int, default=0)
    parser.add_argument("--down-latency-ms", type=int, default=0)
    parser.add_argument("--max-quote-age-ms", type=int, default=2000)
    parser.add_argument("--fill-mode", choices=FILL_MODES, default="fak",
                        help="Paper FAK permits partial fills; paper FOK requires full size on each leg")
    args = parser.parse_args()
    try:
        settings = Settings(args.shares, args.price_cap, args.fee_coefficient,
                            args.decision_seconds_before_open, args.up_latency_ms,
                            args.down_latency_ms, args.max_quote_age_ms, args.fill_mode)
        with args.input_jsonl.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != args.sha256.lower():
                raise ValueError("Projected input SHA-256 mismatch")
            stream.seek(0)
            markets, count = load_markets(line.decode("utf-8") for line in stream)
        report = summarize(markets, count, settings) | {"input_sha256": digest}
        with args.output.open("x", encoding="utf-8") as target:
            json.dump(report, target, default=encode, indent=2, allow_nan=False)
            target.write("\n")
    except (ValueError, ArithmeticError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
