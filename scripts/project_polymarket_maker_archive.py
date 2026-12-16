"""Verify and project frozen historical Polymarket inputs for the passive replay."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import Path

WINDOW_MS = 300_000
DAY_SECONDS = 86_400
OUTCOMES = ("Up", "Down")
CLOCKS = re.compile(rb'"event_ts_ms"\s*:\s*(\d+).*?"recv_ms"\s*:\s*(\d+)')
HEX32 = re.compile(r"0x[0-9a-f]{64}\Z")
TOKEN = re.compile(r"[0-9]+\Z")


def decimal(value):
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError("Non-finite value")
    return value


def normalized(value):
    return format(value.normalize(), "f")


@dataclass(frozen=True)
class Market:
    start: int
    condition: str
    tokens: dict[str, str]
    winner: str
    settle_ms: int
    fee: Decimal
    min_shares: Decimal


@dataclass
class Latest:
    high_event: int = -1
    frame: tuple | None = None

    def update(self, event, recv, payload, valid):
        if valid:
            self.high_event = max(self.high_event, event)
        if self.frame is None or recv >= self.frame[1]:
            self.frame = (event, recv, payload, valid)

    def at(self, cutoff, max_age):
        if self.frame is None:
            return None, "missing"
        event, recv, payload, valid = self.frame
        if not valid:
            return None, "invalid_latest_identity_or_clock"
        if event < self.high_event:
            return None, "reordered_latest"
        if not 0 <= cutoff - event <= max_age or not 0 < cutoff - recv <= max_age:
            return None, "stale_latest"
        return (event, recv, payload), None


def expected_inputs(day):
    return {
        "markets": f"BTC-5m-markets-{day}.jsonl.gz",
        "book": f"BTC-5m-book-{day}.jsonl.gz",
        "best_bid_ask": f"BTC-5m-best_bid_ask-{day}.jsonl.gz",
        "last_trade_price": f"BTC-5m-last_trade_price-{day}.jsonl.gz",
        "twap": f"BTCUSD-twap60s-prices-{day}.csv.gz",
    }


def verify_archive(root, protocol, manifest):
    if manifest["revision"] != protocol["archive_revision"]:
        raise ValueError("Archive revision differs from the frozen protocol")
    files = {}
    for kind, name in expected_inputs(protocol["cohort_utc"]).items():
        record = manifest["files"][name]
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or path.name != name:
            raise ValueError(f"Unexpected manifest path for {name}")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != record["bytes"] or sha != record["sha256"] or sha != record["publisher_lfs_sha256"]:
            raise ValueError(f"Archive size or SHA-256 mismatch for {name}")
        files[kind] = path
    return files


def read_twap(path, boundaries):
    reports = {}
    conflicts = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stamp = int(row["feed_ts_ms"])
            if stamp not in boundaries:
                continue
            receive = int(row["recv_ms"])
            price = int(row["full_accuracy_value"])
            if receive < stamp or price <= 0:
                continue
            previous = reports.get(stamp)
            if previous and previous[1] != price:
                conflicts.add(stamp)
            if previous is None or receive < previous[0]:
                reports[stamp] = receive, price
    for stamp in conflicts:
        reports.pop(stamp, None)
    return reports, conflicts


def verify_market(row, twap, conflicts, protocol):
    start = row["start_sec"]
    end = start + WINDOW_MS // 1000
    raw = row.get("raw") or {}
    slug = f"btc-updown-5m-{start}"
    asset_ids = row.get("token_ids") or []
    condition = row.get("condition_id") or ""
    if (row.get("slug") != slug or raw.get("slug") != slug or row.get("end_sec") != end
            or row.get("asset") != "btc" or row.get("interval_sec") != 300
            or not HEX32.fullmatch(condition) or raw.get("conditionId") != condition
            or json.loads(raw.get("outcomes", "null")) != list(OUTCOMES)
            or json.loads(raw.get("clobTokenIds", "null")) != asset_ids
            or len(asset_ids) != 2 or len(set(asset_ids)) != 2
            or not all(isinstance(token, str) and TOKEN.fullmatch(token) for token in asset_ids)):
        return None, "market_identity_unverified"
    if row.get("resolved") is not True or raw.get("umaResolutionStatus") != "resolved":
        return None, "gamma_settlement_missing"
    if start * 1000 in conflicts or end * 1000 in conflicts:
        return None, "conflicting_twap_boundary"
    first, last = twap.get(start * 1000), twap.get(end * 1000)
    if first is None or last is None:
        return None, "missing_exact_twap_boundary"
    config = raw.get("cryptoMarketConfig") or {}
    if (config.get("twapLookbackSeconds") != 60 or config.get("twapEnabled") is not True
            or str(row.get("strike_value")) != str(first[1])):
        return None, "twap_rule_or_strike_conflict"
    winner = "Up" if last[1] >= first[1] else "Down"
    prices = ["1", "0"] if winner == "Up" else ["0", "1"]
    if row.get("outcome_prices") != prices or json.loads(raw.get("outcomePrices", "null")) != prices:
        return None, "gamma_twap_winner_conflict"
    fee = raw.get("feeSchedule") or {}
    if (fee.get("exponent") != 1 or fee.get("takerOnly") is not True
            or fee.get("rate") is None
            or decimal(fee["rate"]) != decimal(protocol["expected_taker_fee"])):
        return None, "fee_unverified"
    try:
        minimum = decimal(raw["orderMinSize"])
        resolved = datetime.fromisoformat(raw["closedTime"])
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None, "minimum_size_or_settlement_clock_unverified"
    if minimum <= 0 or minimum > decimal(protocol["shares_per_token"]):
        return None, "frozen_size_below_minimum_or_minimum_invalid"
    if resolved.tzinfo is None or (resolve_ms := int(resolved.timestamp() * 1000)) < end * 1000:
        return None, "settlement_clock_unverified"
    market = Market(start, condition, dict(zip(asset_ids, OUTCOMES)), winner,
                    max(resolve_ms, last[0]), decimal(fee["rate"]), minimum)
    return market, None


def market_labels(files, starts, protocol):
    boundaries = {start * 1000 for start in starts}
    boundaries.add(max(boundaries) + WINDOW_MS)
    twap, conflicts = read_twap(files["twap"], boundaries)
    markets, excluded, seen = {}, {}, set()
    with gzip.open(files["markets"], "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (start := row["start_sec"]) not in starts:
                continue
            if start in seen:
                raise ValueError(f"Duplicate scheduled market at {start}")
            seen.add(start)
            try:
                market, reason = verify_market(row, twap, conflicts, protocol)
            except (TypeError, ValueError, InvalidOperation):
                market, reason = None, "invalid_market_record"
            if market is None:
                excluded[start] = reason
            else:
                markets[start] = market
    for start in starts - seen:
        excluded[start] = "market_metadata_missing"
    return markets, excluded, len(twap)


def payload_valid(row, market, kind, event, recv):
    payload = row.get("payload")
    return (isinstance(payload, dict)
            and row.get("event_ts_ms") == event and row.get("recv_ms") == recv
            and row.get("event_type") == kind and payload.get("event_type") == kind
            and 0 < event <= recv
            and payload.get("market") == market.condition
            and payload.get("asset_id") == row.get("asset_id")
            and str(payload.get("timestamp")) == str(event))


def clocked_rows(path, kind, markets, interesting, metrics):
    with gzip.open(path, "rb") as stream:
        for line in stream:
            metrics[f"{kind}_input_rows"] += 1
            match = CLOCKS.search(line)
            if match:
                event, recv = map(int, match.groups())
            else:
                row = json.loads(line)
                try:
                    event, recv = int(row["event_ts_ms"]), int(row["recv_ms"])
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"Archive {kind} has a frame with no verifiable clocks") from exc
            if not interesting(recv % WINDOW_MS):
                continue
            row = json.loads(line)
            by_window = recv // WINDOW_MS * (WINDOW_MS // 1000)
            market = markets.get(by_window)
            if market is None or row.get("slug") != f"btc-updown-5m-{market.start}":
                continue
            side = market.tokens.get(row.get("asset_id"))
            if side is None:
                metrics[f"{kind}_unknown_token"] += 1
                continue
            yield market, side, event, recv, row


def sample_frames(path, kind, markets, offsets, max_age, metrics):
    slots = defaultdict(Latest)

    def needed(relative):
        return any(0 < offset - relative <= max_age for offset in offsets)

    for market, side, event, recv, row in clocked_rows(path, kind, markets, needed, metrics):
        valid = payload_valid(row, market, kind, event, recv)
        for offset in offsets:
            if 0 < market.start * 1000 + offset - recv <= max_age:
                slots[market.start, offset, side].update(event, recv, row.get("payload"), valid)
    return slots


def ladder(side, reverse=False):
    levels = sorted(((decimal(row["price"]), decimal(row["size"])) for row in side), reverse=reverse)
    if (not levels or len(levels) != len({price for price, _ in levels})
            or not all(0 < price < 1 and size > 0 for price, size in levels)):
        raise ValueError("Empty or invalid book levels")
    return levels


def validate_frame(full, bbo):
    event, recv, payload = full
    try:
        bids = ladder(payload["bids"], reverse=True)
        asks = ladder(payload["asks"])
        top = decimal(bbo[2]["best_bid"]), decimal(bbo[2]["best_ask"])
        tick = decimal(payload["tick_size"]) if payload.get("tick_size") is not None else None
        if tick is not None and not 0 < tick < 1:
            raise ValueError("Invalid tick size")
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None, "invalid_ladder_or_bbo"
    if bids[0][0] >= asks[0][0]:
        return None, "crossed_ladder"
    if (bids[0][0], asks[0][0]) != top:
        return None, "independent_bbo_conflict"
    frame = {"valid": True, "event_us": event * 1000, "receive_us": recv * 1000,
             "bids": [list(map(float, column)) for column in zip(*bids)],
             "asks": [list(map(float, column)) for column in zip(*asks)]}
    if tick is not None:
        frame["tick_size"] = float(tick)
    return frame, None


def collect_frames(files, markets, offsets, max_age, metrics):
    sources = {kind: sample_frames(files[kind], kind, markets, offsets, max_age, metrics)
               for kind in ("book", "best_bid_ask")}
    frames = defaultdict(dict)
    counts = defaultdict(Counter)
    for start in sorted(markets):
        for offset in offsets:
            cutoff = start * 1000 + offset
            for side in OUTCOMES:
                key = start, offset, side
                full, book_error = sources["book"].get(key, Latest()).at(cutoff, max_age)
                bbo, bbo_error = sources["best_bid_ask"].get(key, Latest()).at(cutoff, max_age)
                if book_error or bbo_error:
                    if book_error:
                        counts[str(offset)][f"book_{book_error}"] += 1
                    if bbo_error:
                        counts[str(offset)][f"bbo_{bbo_error}"] += 1
                    continue
                frame, error = validate_frame(full, bbo)
                if frame is not None:
                    frames[start].setdefault(str(offset), {})[side] = frame
                    if "tick_size" not in frame:
                        counts[str(offset)]["accepted_side_without_archived_tick"] += 1
                counts[str(offset)][error or "accepted_side"] += 1
    return frames, counts


def distinct_sell(market, side, event, recv, row):
    if not payload_valid(row, market, "last_trade_price", event, recv):
        return None, "invalid_trade_identity_or_clock"
    payload = row["payload"]
    if payload.get("side") != "SELL":
        return None, "not_sell"
    try:
        price, size = decimal(payload["price"]), decimal(payload["size"])
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None, "invalid_trade_price_or_size"
    if not 0 < price < 1 or size <= 0:
        return None, "invalid_trade_price_or_size"
    # Conservative within one millisecond. Retransmissions and indistinguishable
    # genuine prints count once and consume the earliest valid observed receipt.
    fields = (market.condition, row["asset_id"], str(event), normalized(price), normalized(size), "SELL")
    identity = hashlib.sha256("|".join(fields).encode()).hexdigest()
    return {"side": side, "aggressor": "SELL", "event_ms": event, "receive_ms": recv,
            "price": float(price), "size": float(size), "identity": identity}, None


def collect_trades(path, markets, first_arrival, last_cancel, metrics):
    trades = defaultdict(dict)

    def needed(relative):
        return first_arrival < relative < last_cancel

    for market, side, event, recv, row in clocked_rows(path, "last_trade_price", markets, needed, metrics):
        if not needed(event - market.start * 1000):
            metrics["trade_source_outside_union"] += 1
            continue
        trade, error = distinct_sell(market, side, event, recv, row)
        if trade is None:
            metrics[error] += 1
            continue
        prior = trades[market.start].get(trade["identity"])
        if prior is not None:
            metrics["duplicate_sell_print"] += 1
        if prior is None or recv < prior["receive_ms"]:
            trades[market.start][trade["identity"]] = trade
    sort_trade = lambda trade: (trade["event_ms"], trade["receive_ms"], trade["identity"])
    return {start: sorted(rows.values(), key=sort_trade) for start, rows in trades.items()}


def run(root):
    protocol_data = (root / "protocol.json").read_bytes()
    protocol = json.loads(protocol_data)
    manifest = json.loads((root / "nov29-public-input-manifest.json").read_text(encoding="utf-8"))
    files = verify_archive(root, protocol, manifest)
    start = int(datetime.combine(date.fromisoformat(protocol["cohort_utc"]), time(), UTC).timestamp())
    starts = set(range(start, start + DAY_SECONDS, WINDOW_MS // 1000))
    markets, excluded, verified_boundaries = market_labels(files, starts, protocol)
    decision, cancel = protocol["decision_after_open_ms"], protocol["cancel_after_open_ms"]
    scenarios = tuple(protocol["scenarios"].values())
    arrivals = {decision + scenario["entry_latency_ms"] for scenario in scenarios}
    cancels = {cancel + scenario["cancel_latency_ms"] for scenario in scenarios}
    offsets = sorted({decision, *arrivals, *(
        cancel + scenario["cancel_latency_ms"] + scenario["exit_latency_ms"] for scenario in scenarios
    )})
    metrics = Counter()
    frames, frame_counts = collect_frames(files, markets, offsets, protocol["max_book_age_ms"], metrics)
    trades = collect_trades(files["last_trade_price"], markets, min(arrivals), max(cancels), metrics)
    rows = []
    for start in sorted(starts):
        if start in excluded:
            rows.append({"start": start, "status": excluded[start]})
            continue
        market = markets[start]
        rows.append({"start": start, "status": "ok", "winner": market.winner,
                     "settle_ms": market.settle_ms, "fee": str(market.fee),
                     "min_shares": float(market.min_shares), "frames": frames.get(start, {}),
                     "trades": trades.get(start, [])})
    projection = "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    proof = {
        "revision": protocol["archive_revision"],
        "protocol_sha256": hashlib.sha256(protocol_data).hexdigest(),
        "projected_sha256": hashlib.sha256(projection.encode()).hexdigest(),
        "files": {path.name: manifest["files"][path.name] for path in files.values()},
        "scheduled_windows": len(starts),
        "verified_twap_boundaries": verified_boundaries,
        "settlements_verified": len(markets),
        "exclusions": Counter(excluded.values()),
        "checkpoint_counts": frame_counts,
        "windows_with_both_valid_by_checkpoint": {
            str(offset): sum(len(row.get(str(offset), {})) == 2 for row in frames.values())
            for offset in offsets
        },
        "deduplicated_sell_prints": sum(map(len, trades.values())),
        "windows_with_sell_prints": len(trades),
        "stream_counts": metrics,
    }
    return projection, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    args = parser.parse_args()
    if any((args.archive_root / name).exists() for name in ("projected.jsonl", "projection-evidence.json")):
        raise FileExistsError("Projection output already exists")
    projection, proof = run(args.archive_root)
    (args.archive_root / "projected.jsonl").write_bytes(projection.encode())
    (args.archive_root / "projection-evidence.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: proof[key] for key in ("scheduled_windows", "settlements_verified",
                                                  "exclusions", "deduplicated_sell_prints")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
