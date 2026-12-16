"""Independent attribution and holdout for the existing Meme perpetual rule."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev

from scripts import research_meme_modes as baseline
from scripts.research_daily_paper import DAY, HOUR, digest, no_network, utc
from scripts.research_meme_holdouts import archive_records, audit_case, inspect_window, verify_amount


MODE = "perp_long_short"
BROAD = {symbol: {"spot": symbol + "USDT", "multiplier": 1} for symbol in ("BTC", "ETH")}
MIN_GROUP = 5


def read_broad(root, warmup, end):
    first = datetime.fromtimestamp(warmup, UTC).isoformat()
    last = datetime.fromtimestamp(end, UTC).isoformat()
    months = baseline.month_keys(first, last)
    paths = archive_records(root, BROAD)
    result = {}
    expected = set(range(warmup + HOUR, end + 1, HOUR))
    for symbol in BROAD:
        closes = {}
        for month in months:
            path = paths[symbol, "spot", month, None]
            for row in baseline.read_rows(path):
                ts, prices = baseline.closed_bar(row, 1)
                if ts in expected:
                    if ts in closes:
                        raise ValueError(f"Duplicate broad market close {symbol} {ts}")
                    closes[ts] = prices[2]
        if set(closes) != expected:
            raise ValueError(f"Missing verified broad market close {symbol}")
        result[symbol] = closes
    return result


def broad_state(closes, at, lookback=20, high_vol=.03):
    cutoff = at // DAY * DAY
    prices = {symbol: [rows[cutoff - i * DAY] for i in range(lookback, -1, -1)]
              for symbol, rows in closes.items()}
    returns = {symbol: values[-1] / values[0] - 1 for symbol, values in prices.items()}
    if all(r < 0 for r in returns.values()):
        trend = "down"
    elif all(r > 0 for r in returns.values()):
        trend = "up"
    else:
        trend = "mixed"
    basket_log_returns = [mean(math.log(values[i] / values[i - 1]) for values in prices.values())
                          for i in range(1, lookback + 1)]
    vol = stdev(basket_log_returns)
    return {"asof_s": cutoff, "trend": trend, "volatility": "high" if vol >= high_vol else "normal",
            "daily_volatility": vol, "returns_20d": returns}


def filter_short_entries(channels, start, end, regimes):
    return {
        symbol: {
            t: (long_in, short_in and regimes[t]["trend"] == "down", long_out, short_out)
            for t, (long_in, short_in, long_out, short_out) in raw.items() if start <= t < end
        }
        for symbol, raw in channels.items()
    }


def decompose(report, closes, regimes):
    positions, trades = {}, []
    for row in report["ledger"]:
        symbol = row["symbol"]
        if row["event"] == "funding":
            opened = positions[symbol]
            verify_amount(row["quantity"], opened["row"]["quantity"], "open funding quantity")
            opened["funding"] += row["flow_usdt"]
            continue
        if row["event"] != "fill" or row["instrument"] != "perp":
            raise ValueError("Unexpected entry in directional perpetual trade ledger")
        qty = row["quantity"]
        earlier = positions.pop(symbol, None)
        if earlier is None:
            positions[symbol] = {"row": row, "funding": 0.0}
            continue
        left = earlier["row"]
        verify_amount(qty, -left["quantity"], "closed quantity")
        before, after = left["t"], row["t"]
        if before >= after:
            raise ValueError("Invalid round-trip clocks")
        funding = earlier["funding"]
        gross = left["quantity"] * (row["reference"] - left["reference"])
        fee = left["fee"] + row["fee"]
        slip = abs(qty) * (abs(row["execution"] - row["reference"]) +
                           abs(left["execution"] - left["reference"]))
        notion = abs(left["quantity"] * left["reference"])
        exposure = "long" if left["quantity"] > 0 else "short"
        broad_change = mean(series[after] / series[before] - 1 for series in closes.values())
        market_component = notion * broad_change * (1 if exposure == "long" else -1)
        hours = (after - before) / HOUR
        state = regimes[(before - HOUR) // DAY * DAY]
        trades.append({
            "symbol": symbol, "side": exposure, "entry_s": before, "exit_s": after,
            "hours": hours, "entry_notional_usdt": notion, "notional_hours_usdt": notion * hours,
            "turnover_usdt": abs(qty) * (row["execution"] + left["execution"]),
            "gross_price_usdt": gross, "funding_usdt": funding, "fees_usdt": fee,
            "slippage_usdt": slip, "net_usdt": gross + funding - fee - slip,
            "broad_price_proxy_usdt": market_component, "broad_return_holding": broad_change,
            "entry_regime": state, "exit_reason": row["reason"],
        })
    if positions:
        raise ValueError("Unclosed directional position")
    for key in ("gross_price_usdt", "funding_usdt", "fees_usdt", "slippage_usdt", "net_usdt"):
        verify_amount(report[key], sum(t[key] for t in trades), key)
    verify_amount(report["fills"], 2 * len(trades), "complete round-trip count")
    return trades


def trade_summary(rows):
    keys = ("gross_price_usdt", "funding_usdt", "fees_usdt", "slippage_usdt", "net_usdt",
            "turnover_usdt", "notional_hours_usdt", "broad_price_proxy_usdt")
    return {"trades": len(rows), "low_count": len(rows) < MIN_GROUP,
            "median_hours": median_hours(rows), **{key: sum(row[key] for row in rows) for key in keys}}


def median_hours(rows):
    from statistics import median
    return median(row["hours"] for row in rows) if rows else None


def group_trades(rows):
    grouping = {"regime": defaultdict(list), "side": defaultdict(list),
                "holding": defaultdict(list), "symbol": defaultdict(list)}
    for row in rows:
        state = row["entry_regime"]
        grouping["regime"]["/".join((state["trend"], state["volatility"], row["side"]))].append(row)
        grouping["side"][row["side"]].append(row)
        grouping["symbol"][row["symbol"]].append(row)
        hours = row["hours"]
        holding = "under_24h" if hours < 24 else "24_to_under_72h" if hours < 72 else "72h_or_more"
        grouping["holding"][holding].append(row)
    return {dimension: {k: trade_summary(v) for k, v in groups.items()}
            for dimension, groups in grouping.items()}


def run_window(directory, broad, window, plan, exploration_ledger=None):
    coverage, volumes, end = inspect_window(directory, plan["assets"], window)
    result = {"coverage": coverage, "cases": {}, "status": "insufficient_verified_common_hours"}
    if end is None:
        return result
    warmup, start = (utc(window[k]) for k in ("warmup", "start"))
    end_date = datetime.fromtimestamp(end, UTC).isoformat()
    markets, proofs = baseline.load_markets(directory, plan["assets"], warmup, end,
                                             baseline.month_keys(window["warmup"], end_date))
    closes = read_broad(broad, warmup, end)
    lookback = plan["regime"]["day_lookback"]
    high_vol = plan["regime"]["high_volatility_daily_std"]
    regimes = {t: broad_state(closes, t, lookback, high_vol)
               for t in range(start, end + 1, DAY)}
    channels = {s: baseline.channel_signals(m, warmup, end) for s, m in markets.items()}
    variants = {"original": channels,
                "static_long": {s: {start: (True, False, False, False)} for s in markets},
                "static_short": {s: {start: (False, True, False, False)} for s in markets}}
    if exploration_ledger is None:
        variants["short_filter"] = filter_short_entries(channels, start, end, regimes)
    elif "net_usdt" in exploration_ledger:
        result["historical_reported_net"] = exploration_ledger["net_usdt"]
    result.update(status="replayed", broad_start_to_end_returns={
        s: values[end] / values[start] - 1 for s, values in closes.items()},
        broad_day_counts={state: sum(r["trend"] == state for r in regimes.values())
                          for state in ("down", "up", "mixed")},
        sources=proofs, cash_baseline={"net_usdt": 0, "max_drawdown_pct": 0, "fills": 0})
    for mode, rules in variants.items():
        result["cases"][mode] = {}
        for name, slip in plan["slippage_pct_per_side"].items():
            try:
                report = baseline.replay(markets, rules, start, end, plan, MODE, slip)
                audit = audit_case(report, markets, volumes, plan, MODE, slip / 100)
                trades = decompose(report, closes, regimes)
                status = "reconciled" if not audit["zero_liquidity_fills"] else "liquidity_unverified"
                result["cases"][mode][name] = {"status": status, **report, "audit": audit, "trades": trades,
                                              "attribution": trade_summary(trades),
                                              "groups": group_trades(trades)}
            except (ValueError, KeyError) as exc:
                result["cases"][mode][name] = {"status": "invalid", "reason": str(exc)}
    return result


def acceptance(windows, settings):
    checks = []
    for window in windows:
        for name in ("base", "stress"):
            base = window["cases"].get("original", {}).get(name, {})
            variant = window["cases"].get("short_filter", {}).get(name, {})
            if base.get("status") != "reconciled" or variant.get("status") != "reconciled":
                checks.append({"scenario": name, "verified": False})
                continue
            shorts = [trade for trade in variant["trades"] if trade["side"] == "short"]
            days = {row["entry_s"] // DAY for row in shorts}
            result = {
                "scenario": name, "verified": True, "short_trades": len(shorts), "entry_days": len(days),
                "sample_adequate": len(shorts) >= settings["minimum_short_round_trips_per_window"]
                                   and len(days) >= settings["minimum_distinct_short_entry_utc_days"],
                "positive_net": variant["net_usdt"] > 0,
                "improved_original": variant["net_usdt"] > base["net_usdt"],
                "within_drawdown": variant["max_drawdown_pct"] <= settings["drawdown_cap_pct"],
            }
            checks.append(result)
    if not checks or not all(row["verified"] for row in checks):
        status = "coverage_unverified"
    elif not all(row["positive_net"] and row["improved_original"] and row["within_drawdown"] for row in checks):
        status = "failed_frozen_economic_gate"
    elif not all(row["sample_adequate"] for row in checks):
        status = "sample_insufficient"
    else:
        status = "passes_frozen_two_window_gate"
    return {"status": status, "checks": checks}


def evaluate(plan_path, action):
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if digest(Path(baseline.__file__).read_bytes()) != plan["baseline_source_sha256"]:
        raise ValueError("Research baseline changed after freeze")
    artifact_root = plan_path.parent
    broad = artifact_root / "broad"
    windows = []
    if action == "exploration":
        for source in plan["exploration_sources"]:
            directory = artifact_root.parent / source["parent"]
            prior = json.loads((directory / source["report"]).read_text(encoding="utf-8"))
            for entry in prior["windows"]:
                window = entry["window"] if "window" in entry else entry["coverage"]["planned"]
                clean = dict(window)
                if "coverage" in entry:
                    end = entry["coverage"]["verified_through_s"]
                    clean["end"] = datetime.fromtimestamp(end, UTC).isoformat()
                ledger = entry["modes"][MODE]["base"]
                windows.append(run_window(directory / clean["market"], broad, clean, plan, ledger))
    else:
        for window in plan["evaluation_utc"]:
            windows.append(run_window(artifact_root / window["market"], broad, window, plan))
    result = {"plan_sha256": digest(raw), "action": action, "windows": windows}
    if action == "holdout":
        result["acceptance"] = acceptance(windows, plan["acceptance"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("action", choices=("exploration", "holdout"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    report = evaluate(args.plan, args.action)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
