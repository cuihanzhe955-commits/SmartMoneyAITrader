"""Retest the frozen Meme strategy on new official historical archives, offline."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts import research_meme_modes as baseline
from scripts.research_daily_paper import DAY, HOUR, digest, no_network, utc

HOUR_MS = HOUR * 1000
TOLERANCE = 30_000
KINDS = ("spot", "perp", "mark", "funding")


@dataclass(frozen=True)
class TradeVolume:
    quote: float
    trades: int


def trade_volume(row):
    reading = TradeVolume(float(row[7]), int(row[8]))
    if not math.isfinite(reading.quote) or reading.quote < 0 or reading.trades < 0:
        raise ValueError("Invalid historical quote volume or trade count")
    return reading


def archive_records(directory, assets):
    manifest = json.loads((directory / "data-manifest.json").read_text("utf-8"))
    records = {}
    for record in manifest:
        symbol, kind = record["symbol"], record["kind"]
        asset, month = assets[symbol], record["month"]
        supplement = record.get("cadence") == "daily"
        day = record["date"] if supplement else None
        if supplement:
            if kind != "mark" or not day.startswith(month + "-"):
                raise ValueError("Only exact official daily mark supplements are admissible")
            url = baseline.expected_url(asset, kind, month).replace("/monthly/", "/daily/").replace(
                f"-{month}.zip", f"-{day}.zip")
        else:
            url = baseline.expected_url(asset, kind, month)
        key = (symbol, kind, month, day)
        if key in records:
            raise ValueError(f"Duplicate archive manifest key: {key}")
        records[key] = baseline.verified_archive(directory, record, url)
    return records


def funding_coverage(events, warmup, end):
    """Return boundaries where a scheduled settlement is missing, without imputing it."""
    first_ms, end_ms = warmup * 1000, end * 1000
    active = sorted((t, interval, rate) for t, interval, rate in events if first_ms < t <= end_ms)
    if not active:
        return [first_ms + HOUR_MS]
    if any(not (0 < i <= 8 and math.isfinite(r) and abs(r) < 1) for _, i, r in active):
        raise ValueError("Invalid historical funding interval or rate")
    effective = [baseline.funding_clock(t) for t, _, _ in active]
    if len(set(effective)) != len(effective):
        raise ValueError("Historical funding observations collide")
    gaps = []
    if active[0][0] > first_ms + active[0][1] * HOUR_MS + TOLERANCE:
        gaps.append(first_ms + active[0][1] * HOUR_MS)
    for (prev_t, prev_interval, _), (cur_t, cur_interval, _) in zip(active, active[1:]):
        if cur_t - prev_t > max(prev_interval, cur_interval) * HOUR_MS + TOLERANCE:
            gaps.append(baseline.funding_clock(prev_t) + prev_interval * HOUR_MS)
    next_due = effective[-1] + active[-1][1] * HOUR_MS
    if next_due <= end_ms:
        # An archive can stop exactly one interval before midnight. A missing
        # boundary settlement must precede the forced close in the original replay.
        gaps.append(next_due)
    return gaps


def inspect_window(directory, assets, window):
    warmup, start, end = (utc(window[key]) for key in ("warmup", "start", "end"))
    months = baseline.month_keys(window["warmup"], window["end"])
    expected = set(range(warmup + HOUR, end + 1, HOUR))
    records = archive_records(directory, assets)
    issues, volumes, stats = [], {}, {}
    for symbol, asset in assets.items():
        for kind in KINDS:
            selected = []
            for month in months:
                key = (symbol, kind, month, None)
                if key not in records:
                    missing_month = utc(month + "-01")
                    issues.append({"symbol": symbol, "kind": kind, "missing_month": month,
                                   "first_unavailable_s": missing_month + HOUR})
                selected.extend(path for (s, k, m, _), path in records.items()
                                if (s, k, m) == (symbol, kind, month))
            if kind == "funding":
                events = [(int(row[0]), int(row[1]), float(row[2])) for path in selected
                          for row in baseline.read_rows(path)]
                gaps = funding_coverage(events, warmup, end)
                stats[f"{symbol}/{kind}"] = {"observations": len(events)}
                if gaps:
                    issues.append({"symbol": symbol, "kind": kind, "missing_settlements_ms": gaps,
                                   "first_unavailable_s": min(gaps) // 1000})
                continue
            seen = set()
            multiplier = 1 if kind == "spot" else asset["multiplier"]
            for path in selected:
                for row in baseline.read_rows(path):
                    close, _ = baseline.closed_bar(row, multiplier)
                    if close not in expected:
                        continue
                    if close in seen:
                        raise ValueError(f"Duplicate {symbol}/{kind} candle at {close}")
                    seen.add(close)
                    if kind in ("spot", "perp"):
                        volumes[symbol, kind, close] = trade_volume(row)
            missing = sorted(expected - seen)
            stats[f"{symbol}/{kind}"] = {"observed_hours": len(seen)}
            if missing:
                issues.append({"symbol": symbol, "kind": kind, "missing_candle_closes_s": missing,
                               "first_unavailable_s": missing[0]})
    if issues:
        first_unavailable = min(row["first_unavailable_s"] for row in issues)
        end = min(end, (first_unavailable - 1) // HOUR * HOUR)
    coverage = {"planned": window, "verified_through_s": end, "issues": issues, "fields": stats}
    return coverage, volumes, end if end - start >= 14 * DAY else None


def verify_amount(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError(f"Ledger mismatch for {label}")


def audit_case(result, markets, volumes, plan, mode, slip):
    positions, settlements = {}, {}
    cash = minimum_cash = plan["initial_usdt"]
    totals = defaultdict(float)
    worst_hour, worst_day, zero_lot = 0.0, 0.0, 0
    min_hour_quote = math.inf
    count = 0
    paired = defaultdict(dict)
    for row in result["ledger"]:
        symbol = row["symbol"]
        market = markets[symbol]
        qty = row["quantity"]
        if row["event"] == "funding":
            key = (symbol, row["t_ms"])
            if key in settlements or (symbol, "perp") not in positions:
                raise ValueError("Funding without an eligible unique open perpetual position")
            event = (row["t_ms"], row["raw_t_ms"], row["rate"])
            if event not in market.funding:
                raise ValueError("Funding ledger has no matching historical settlement")
            expected_mark = market.bars["mark"][row["t_ms"] // HOUR_MS * HOUR][2]
            verify_amount(row["mark"], expected_mark, "funding mark")
            verify_amount(qty, positions[symbol, "perp"]["quantity"], "funding quantity")
            flow = -qty * expected_mark * row["rate"]
            verify_amount(row["flow_usdt"], flow, "funding flow")
            settlements[key] = flow
            totals["funding"] += flow
            cash += flow
            minimum_cash = min(minimum_cash, cash)
            continue
        if row["event"] != "fill":
            raise ValueError("Unknown ledger event")
        instrument, t = row["instrument"], row["t"]
        key = (symbol, instrument)
        reference = market.bars[instrument][t][2]
        verify_amount(row["reference"], reference, "fill reference")
        execution = reference * (1 + math.copysign(slip, qty))
        verify_amount(row["execution"], execution, "modeled execution")
        notional = abs(qty * execution)
        fee = notional * plan["cost_pct_per_side"][instrument] / 100
        verify_amount(row["fee"], fee, "fees")
        totals["fees"] += fee
        totals["slippage"] += abs(qty) * abs(execution - reference)
        earlier = positions.pop(key, None)
        if earlier is None:
            positions[key] = row
            cash -= notional + fee
        else:
            verify_amount(qty, -earlier["quantity"], "closing quantity")
            opening_quantity = earlier["quantity"]
            collateral = abs(opening_quantity * earlier["execution"])
            cash += collateral + opening_quantity * (execution - earlier["execution"]) - fee
            totals["gross"] += opening_quantity * (reference - earlier["reference"])
            if instrument == "perp":
                for effective, _, _ in market.funding:
                    if earlier["t"] * 1000 < effective <= t * 1000 and (symbol, effective) not in settlements:
                        raise ValueError("Missing funding for a held perpetual across a historical event")
        minimum_cash = min(minimum_cash, cash)
        if mode in ("spot_perp_hedge", "hedged_hold"):
            group = paired[symbol, t]
            if instrument in group:
                raise ValueError("Duplicate hedge leg at the same clock")
            group[instrument] = qty
        observed = volumes.get((symbol, instrument, t))
        days = [volumes.get((symbol, instrument, t - i * HOUR)) for i in range(1, 25)]
        if observed is None or any(item is None for item in days):
            raise ValueError(f"Liquidity history missing at {symbol}/{instrument}/{t}")
        quote_24h = sum(item.quote for item in days)
        trades_24h = sum(item.trades for item in days)
        if min(observed.quote, observed.trades, quote_24h, trades_24h) <= 0:
            zero_lot += 1
        else:
            min_hour_quote = min(min_hour_quote, observed.quote)
            worst_hour = max(worst_hour, notional / observed.quote)
            worst_day = max(worst_day, notional / quote_24h)
        count += 1
    if positions:
        raise ValueError("Ledger closes with unresolved positions")
    for group in paired.values():
        if set(group) != {"spot", "perp"}:
            raise ValueError("Missing hedge leg")
        verify_amount(group["spot"], -group["perp"], "equal hedge base quantity")
    verify_amount(result["fills"], count, "fill count")
    for source, reconstructed in (("gross_price_usdt", "gross"), ("funding_usdt", "funding"),
                                  ("fees_usdt", "fees"), ("slippage_usdt", "slippage")):
        verify_amount(result[source], totals[reconstructed], source)
    net = totals["gross"] + totals["funding"] - totals["fees"] - totals["slippage"]
    verify_amount(result["net_usdt"], net, "net PnL")
    verify_amount(result["end_nav_usdt"], cash, "final reconstructed cash")
    verify_amount(cash, plan["initial_usdt"] + net, "independent PnL against cash movements")
    return {
        "net_usdt": net, "fills": count, "funding_cashflows": len(settlements),
        "minimum_free_cash_usdt": minimum_cash,
        "max_fill_to_hour_quote_pct": worst_hour * 100 if count else None,
        "max_fill_to_previous_24h_quote_pct": worst_day * 100 if count else None,
        "min_observed_fill_hour_quote_usdt": min_hour_quote if math.isfinite(min_hour_quote) else None,
        "zero_liquidity_fills": zero_lot,
    }


def run(plan_path, *, modes=baseline.MODES):
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    baseline_hash = digest(Path(baseline.__file__).read_bytes())
    if baseline_hash != plan["baseline_source_sha256"]:
        raise ValueError("Baseline strategy differs from the frozen code")
    all_results = {"plan_sha256": digest(raw), "baseline_source_sha256": baseline_hash, "windows": []}
    for window in plan["evaluation_utc"]:
        directory = plan_path.parent / window["market"]
        coverage, volumes, end = inspect_window(directory, plan["assets"], window)
        outcome = {"coverage": coverage, "modes": {}}
        all_results["windows"].append(outcome)
        if end is None:
            outcome["status"] = "insufficient_verified_common_hours"
            continue
        warmup, start = utc(window["warmup"]), utc(window["start"])
        from datetime import UTC, datetime
        verified_end = datetime.fromtimestamp(end, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        markets, proofs = baseline.load_markets(directory, plan["assets"], warmup, end,
                                                 baseline.month_keys(window["warmup"], verified_end))
        channels = {s: baseline.channel_signals(m, warmup, end) for s, m in markets.items()}
        outcome.update(status="replayed", sources=proofs)
        for mode in modes:
            outcome["modes"][mode] = {}
            for scenario, slip in plan["slippage_pct_per_side"].items():
                try:
                    report = baseline.replay(markets, channels, start, end, plan, mode, slip)
                    audit = audit_case(report, markets, volumes, plan, mode, slip / 100)
                except ValueError as error:
                    outcome["modes"][mode][scenario] = {"status": "invalid", "reason": str(error)}
                    continue
                status = "liquidity_unverified" if audit["zero_liquidity_fills"] else "reconciled"
                outcome["modes"][mode][scenario] = {"status": status, "audit": audit, **report}
    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    result = run(args.plan)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
