"""Project native PendulumFlow L2 events into three frozen offline replay checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

if __package__:
    from . import research_polymarket_l2_replay as replay
else:
    import research_polymarket_l2_replay as replay


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
OFFSETS_MS = (45_000, 43_500, 42_000)
MAX_AGE_US = 2_000_000
DEPTH_KINDS = {"book", "price_change", "tick_size_change"}


def micros(stamp: datetime) -> int:
    delta = stamp - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def as_time(value: int) -> datetime:
    return EPOCH + timedelta(microseconds=value)


@dataclass(frozen=True)
class MarketSpec:
    slug: str
    condition: str
    opened: datetime
    closed: datetime
    tokens: dict
    winner: str
    resolution_observed_at: datetime

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return tuple(micros(self.opened) - offset * 1000 for offset in OFFSETS_MS)


def load_specs(gamma: list, resolution: dict) -> dict[str, MarketSpec]:
    # The independent resolution list fixes the cohort. Gamma may include
    # additional markets other than the ones selected for this archive replay.
    metadata = {}
    for entry in gamma:
        slug = entry["slug"]
        if slug in metadata:
            raise ValueError(f"Duplicate Gamma market {slug}")
        metadata[slug] = entry
    specs = {}
    for match in resolution["matches"]:
        slug = match["slug"]
        if slug in specs or not slug.startswith("btc-updown-5m-"):
            raise ValueError(f"Duplicate or unsupported BTC market {slug}")
        entry = metadata[slug]
        meta = entry["metadata"]
        opened = as_time(int(slug.rsplit("-", 1)[1]) * 1_000_000)
        closed = replay.utc_timestamp(meta["endDate"])
        sides = json.loads(meta["outcomes"])
        tokens = dict(zip(sides, json.loads(meta["clobTokenIds"]), strict=True))
        prices = dict(zip(sides, map(Decimal, json.loads(meta["outcomePrices"])), strict=True))
        winner = match["direction"]
        if (entry["http_status"] != 200 or meta["slug"] != slug or meta["closed"] is not True
                or match["winner_token_matches"] is not True or match["condition_matches"] is not True
                or len(sides) != 2 or set(tokens) != set(replay.SIDES)
                or len(set(tokens.values())) != 2 or any(not isinstance(t, str) or not t for t in tokens.values())
                or winner not in tokens or prices[winner] != 1 or sum(prices.values()) != 1
                or closed - opened != replay.WINDOW or replay.utc_timestamp(entry["start_utc"]) != opened):
            raise ValueError(f"Unverified market identity or outcome for {slug}")
        delay = match["collector_delay_after_end_ms"]
        if type(delay) is not int or delay < 0:
            raise ValueError(f"Invalid observed settlement delay for {slug}")
        condition = meta["conditionId"]
        if not isinstance(condition, str) or not condition:
            raise ValueError(f"Missing condition ID for {slug}")
        specs[slug] = MarketSpec(slug, condition, opened, closed, tokens, winner,
                                 closed + timedelta(milliseconds=delay))
    if not specs:
        raise ValueError("No independently matched market outcomes")
    return specs


def depth(levels: list) -> dict:
    if not isinstance(levels, list):
        raise ValueError("Missing depth ladder")
    prices = sorted((replay.amount(level["price"]), replay.amount(level["size"])) for level in levels)
    return dict(replay.ladder([price for price, _ in prices], [size for _, size in prices], ascending=True))


@dataclass
class BookState:
    bids: dict = field(default_factory=dict)
    asks: dict = field(default_factory=dict)
    counters: Counter = field(default_factory=Counter)
    received: int | None = None
    last_sequence: int | None = None
    last_venue: int | None = None
    error: str | None = "no_anchor"
    deltas_since_anchor: int = 0

    def invalidate(self, reason: str) -> None:
        self.error = reason
        self.bids.clear()
        self.asks.clear()
        self.deltas_since_anchor = 0
        self.counters[reason] += 1

    def update(self, received: int, sequence: int, venue: int, row: dict) -> None:
        if venue * 1000 > received:
            self.last_sequence = sequence
            self.received = received
            self.invalidate("venue_after_receive")
            return
        regressed = ((self.last_sequence is not None and sequence <= self.last_sequence)
                     or (self.last_venue is not None and venue < self.last_venue))
        self.last_sequence, self.last_venue = sequence, venue
        if not regressed and row["event_type"] == "price_change" and self.error is not None:
            self.counters["delta_while_unanchored"] += 1
            return
        self.received = received
        if regressed:
            self.invalidate("sequence_or_venue_regression")
        elif row["event_type"] == "tick_size_change":
            self.invalidate("tick_size_reset")
        elif row["event_type"] == "book":
            self.anchor(row)
        else:
            self.delta(row)

    def anchor(self, row: dict) -> None:
        try:
            bids, asks = depth(row["bids"]), depth(row["asks"])
        except (KeyError, ValueError, TypeError):
            self.invalidate("malformed_anchor")
            return
        if bids and asks and max(bids) >= min(asks):
            self.invalidate("crossed_anchor")
            return
        if self.error is None and self.deltas_since_anchor:
            self.counters["reanchor_with_prior_deltas"] += 1
            if self.bids != bids or self.asks != asks:
                self.counters["reanchor_depth_changed"] += 1
        self.bids, self.asks = bids, asks
        self.error = None
        self.deltas_since_anchor = 0
        self.counters["anchors"] += 1

    def delta(self, row: dict) -> None:
        try:
            price, size = replay.amount(row["price"]), replay.amount(row["size"])
            target = {"BUY": self.bids, "SELL": self.asks}[row["side"]]
            # Endpoint values denote empty sides when the source supplies
            # them. A null/missing source top has no comparison evidence.
            bid = None if row.get("best_bid") is None else replay.amount(row["best_bid"])
            ask = None if row.get("best_ask") is None else replay.amount(row["best_ask"])
            if (not 0 < price < 1 or size < 0 or (bid is not None and not 0 <= bid < 1)
                    or (ask is not None and not 0 < ask <= 1)):
                raise ValueError("Invalid delta price, size or source top")
        except (KeyError, ValueError, TypeError):
            self.invalidate("malformed_delta")
            return
        if size:
            target[price] = size
        else:
            target.pop(price, None)
        actual_bid, actual_ask = max(self.bids, default=0), min(self.asks, default=1)
        if actual_bid >= actual_ask:
            self.invalidate("crossed_delta")
        elif (bid is not None and bid != actual_bid) or (ask is not None and ask != actual_ask):
            self.invalidate("source_top_conflict")
        else:
            self.counters["deltas_applied"] += 1
            self.counters["delta_top_checks"] += int(bid is not None or ask is not None)
            self.deltas_since_anchor += 1

    def materialize(self, market: MarketSpec, side: str) -> dict:
        bids, asks = sorted(self.bids.items(), reverse=True), sorted(self.asks.items())
        return {
            "market_slug": market.slug, "token_id": market.tokens[side], "outcome": side,
            "market_end_at": market.closed, "captured_at": as_time(self.received),
            "bid_prices": [p for p, _ in bids], "bid_sizes": [q for _, q in bids],
            "ask_prices": [p for p, _ in asks], "ask_sizes": [q for _, q in asks],
            "crossed": self.error is not None, "is_winning_outcome": side == market.winner,
        }


def checkpoints(events: list, market: MarketSpec, side: str) -> tuple[list, dict]:
    events.sort(key=lambda event: event[:2])
    state = BookState()
    frames = {}
    reports = []
    cursor = 0
    for cutoff in market.checkpoints:
        while cursor < len(events) and events[cursor][0] <= cutoff:
            state.update(*events[cursor])
            cursor += 1
        age = cutoff - state.received if state.received is not None else None
        status = state.error or ("stale" if age > MAX_AGE_US else "ready")
        reports.append({"cutoff": as_time(cutoff), "status": status, "age_us": age,
                        "ask_levels": len(state.asks) if status == "ready" else 0,
                        "bid_levels": len(state.bids) if status == "ready" else 0})
        if state.received is not None:
            # A reset known by this cutoff must mask older eligible quotes.
            frames[state.received] = state.materialize(market, side)
    return list(frames.values()), {"events_seen": cursor, "counts": state.counters,
                                  "checkpoints": reports}


def project(specs: dict[str, MarketSpec], paths: list[Path], witness: str) -> tuple[list, dict]:
    streams = defaultdict(list)
    sources = []
    counts = Counter()
    cutoffs = {slug: spec.checkpoints[-1] for slug, spec in specs.items()}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for number, line in enumerate(source, 1):
                digest.update(line)
                counts["input_rows"] += 1
                try:
                    row = json.loads(line, parse_float=Decimal)
                    slug = row["market_slug"]
                    if slug not in specs or row["event_type"] not in DEPTH_KINDS:
                        counts["outside_depth_cohort"] += 1
                        continue
                    if row["source_witness"] != witness:
                        counts["other_witness_rows"] += 1
                        continue
                    received = int(row["received_us"])
                    if received > cutoffs[slug]:
                        counts["after_final_cutoff"] += 1
                        continue
                    side, spec = row["outcome"], specs[slug]
                    if row["condition_id"] != spec.condition or spec.tokens[side] != row["token_id"]:
                        raise ValueError("Archive condition or token differs from verified metadata")
                    sequence, venue = int(row["sequence"]), int(row["venue_ms"])
                    if min(received, sequence, venue) < 0:
                        raise ValueError("Negative archive clock or sequence")
                    streams[slug, side].append((received, sequence, venue, row))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{path.name}:{number}: {error}") from error
        sources.append({"file": path.name, "sha256": digest.hexdigest()})

    frames = []
    markets = []
    for spec in sorted(specs.values(), key=lambda item: item.opened):
        sides, market_frames = {}, []
        for side in replay.SIDES:
            projected, sides[side] = checkpoints(streams[spec.slug, side], spec, side)
            market_frames.append(projected)
        included = all(market_frames)
        if included:
            frames.extend(row for side in market_frames for row in side)
        markets.append({"market_slug": spec.slug, "included": included,
                        "market_open": spec.opened, "market_close": spec.closed,
                        "settlement_observed_at_ms_resolution": spec.resolution_observed_at,
                        "reason": None if included else "missing_token_frames",
                        "sides": sides})
    return frames, {"scope": "three fixed archive checkpoints only; no continuous NAV grid",
                    "witness": witness, "offsets_before_open_ms": OFFSETS_MS,
                    "quote_age_diagnostic_limit_us": MAX_AGE_US,
                    "input_files": sources, "input_counts": counts,
                    "target_markets": len(markets),
                    "included_markets": sum(market["included"] for market in markets),
                    "markets": markets}


def encode(value):
    if isinstance(value, Decimal):
        # Native prices and sizes in the archive are emitted as finite JSON numbers.
        return float(value)
    return replay.encode(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", nargs="+", type=Path)
    parser.add_argument("--gamma", required=True, type=Path)
    parser.add_argument("--resolution", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--witness", default="e")
    args = parser.parse_args()
    try:
        if args.output.resolve() == args.coverage.resolve() or args.output.exists() or args.coverage.exists():
            raise ValueError("Specify two distinct, new output files")
        raw_gamma, raw_resolution = args.gamma.read_bytes(), args.resolution.read_bytes()
        specs = load_specs(json.loads(raw_gamma), json.loads(raw_resolution))
        rows, report = project(specs, args.events, args.witness)
        payload = "".join(json.dumps(row, default=encode, allow_nan=False) + "\n" for row in rows).encode()
        report.update(gamma_sha256=hashlib.sha256(raw_gamma).hexdigest(),
                      resolution_sha256=hashlib.sha256(raw_resolution).hexdigest(),
                      projection_sha256=hashlib.sha256(payload).hexdigest(),
                      projected_rows=len(rows))
        with args.output.open("xb") as output:
            output.write(payload)
        with args.coverage.open("x", encoding="utf-8") as coverage:
            json.dump(report, coverage, default=encode, indent=2, allow_nan=False)
            coverage.write("\n")
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
