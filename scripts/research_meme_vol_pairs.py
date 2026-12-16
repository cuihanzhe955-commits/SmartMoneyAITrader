"""Offline paired diagnostic. Volatility labels never feed the original trading rule."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime, UTC
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import mean
import sys

from scripts import research_meme_modes as engine
from scripts.fetch_meme_vol_pairs import ROOT, LOCK, gather, protocol
from scripts.research_daily_paper import DAY, HOUR, digest, no_network, utc
from scripts.research_meme_holdouts import audit_case, inspect_window
from scripts.research_meme_perp_regime import MODE, broad_state, decompose, read_broad, trade_summary

COSTS = ("base", "stress")
LEVELS = ("normal", "high")


def down_short(trade):
    return trade["side"] == "short" and trade["entry_regime"]["trend"] == "down"


def per_100(trade, adjusted=False):
    amount = trade["entry_notional_usdt"]
    if not isfinite(amount) or amount <= 0:
        raise ValueError("Invalid entry exposure")
    net = trade["net_usdt"] - (trade["broad_price_proxy_usdt"] if adjusted else 0)
    return 100 * net / amount


def match_trades(trades):
    pending = defaultdict(deque)
    seen, result = set(), []
    for trade in sorted(filter(down_short, trades), key=lambda row: row["entry_s"]):
        group = (trade["month"], trade["symbol"])
        key = (*group, trade["entry_s"])
        if key in seen:
            raise ValueError("Duplicate short entry")
        seen.add(key)
        level = trade["entry_regime"]["volatility"]
        if level not in LEVELS:
            raise ValueError("Unknown volatility stratum")
        other = "normal" if level == "high" else "high"
        queue = pending[*group, other]
        if not queue:
            pending[*group, level].append(trade)
            continue
        pair = {level: trade, other: queue.popleft()}
        normal, high = (pair[k] for k in LEVELS)
        result.append({"month": group[0], "symbol": group[1],
                       "normal_s": normal["entry_s"], "high_s": high["entry_s"],
                       "normal_hours": normal["hours"], "high_hours": high["hours"],
                       "normal_net_per100": per_100(normal), "high_net_per100": per_100(high),
                       "gap": per_100(normal) - per_100(high),
                       "adjusted_gap": per_100(normal, True) - per_100(high, True)})
    return result


def sensitivity(pairs):
    def average(subset):
        return {key: mean(p[key] for p in subset) for key in ("gap", "adjusted_gap")}
    if not pairs:
        return {}
    checks = {"all": average(pairs)}
    for group in ("symbol", "month"):
        for value in sorted({p[group] for p in pairs}):
            rows = [p for p in pairs if p[group] != value]
            if rows:
                checks[f"except_{group}_{value}"] = average(rows)
    if len(pairs) > 1:
        for i in range(len(pairs)):
            checks[f"except_pair_{i}"] = average(pairs[:i] + pairs[i + 1:])
    return checks


def assess(by_cost, gate, complete):
    details, identities = {}, {}
    adequate = complete and set(by_cost) == set(COSTS)
    for cost in COSTS:
        rows = by_cost.get(cost, [])
        ids = [(p["month"], p["symbol"], p["normal_s"], p["high_s"]) for p in rows]
        identities[cost] = sorted(ids)
        days = {((n - HOUR) // DAY, (h - HOUR) // DAY) for _, _, n, h in ids}
        used = {(m, s, t) for m, s, n, h in ids for t in (n, h)}
        support = {"pairs": len(ids), "symbols": len({r[1] for r in ids}),
                   "months": len({r[0] for r in ids}), "unique_decision_day_pairs": len(days)}
        enough = (len(used) == len(ids) * 2 and
                  all(v >= gate["minimum_" + k] for k, v in support.items()))
        adequate = adequate and enough
        details[cost] = {"support": support, "sufficient": enough}
    same = identities["base"] == identities["stress"]
    verdict = "UNVERIFIED"
    if adequate and same:
        for cost in COSTS:
            details[cost]["sensitivity"] = sensitivity(by_cost[cost])
        success = all(value > 0 for item in details.values() for row in item["sensitivity"].values()
                      for value in row.values())
        verdict = "REPEATED" if success else "NOT_REPEATED"
    return {"verdict": verdict, "complete": complete, "same_pairs": same, "evidence": details}


def describe(rows):
    summary = trade_summary(rows)
    summary["net_less_broad_usdt"] = summary["net_usdt"] - summary["broad_price_proxy_usdt"]
    summary["decision_days"] = len({(r["entry_s"] - HOUR) // DAY for r in rows})
    summary["mean_net_per100"] = mean(per_100(r) for r in rows) if rows else None
    summary["mean_residual_per100"] = mean(per_100(r, True) for r in rows) if rows else None
    absolute = fsum(abs(r["net_usdt"]) for r in rows)
    top = sorted(rows, key=lambda r: -abs(r["net_usdt"]))[:2]
    summary["top_two_abs_share"] = fsum(abs(r["net_usdt"]) for r in top) / absolute if absolute else None
    summary["top_two"] = [{k: r[k] for k in ("month", "symbol", "entry_s", "net_usdt")} for r in top]
    summary["without_top_two_usdt"] = summary["net_usdt"] - fsum(r["net_usdt"] for r in top)
    for k in ("month", "symbol"):
        summary["by_" + k] = {}
        for key in sorted({r[k] for r in rows}):
            selected = [r for r in rows if r[k] == key]
            summary["by_" + k][key] = {
                "n": len(selected), "net_usdt": fsum(r["net_usdt"] for r in selected),
                "abs_share": fsum(abs(r["net_usdt"]) for r in selected) / absolute if absolute else None}
    return summary


def replay_month(root, window, plan):
    start, warmup = utc(window["start"]), utc(window["warmup"])
    end = utc(window["end"]) - HOUR
    strict = {**window, "end": datetime.fromtimestamp(end, UTC).isoformat()}
    coverage, volumes, verified = inspect_window(root / "meme", plan["assets"], strict)
    if verified != end or coverage["issues"]:
        return {"month": window["start"][:7], "status": "missing_data", "coverage": coverage}
    markets, _ = engine.load_markets(root / "meme", plan["assets"], warmup, end,
                                     engine.month_keys(strict["warmup"], strict["end"]))
    closes = read_broad(root / "broad", warmup, end)
    rules = {s: engine.channel_signals(m, warmup, end) for s, m in markets.items()}
    variants = {
        "original": rules,
        "static_short": {s: {start: (False, True, False, False)} for s in markets},
        "static_long": {s: {start: (True, False, False, False)} for s in markets},
        "cash": {s: {} for s in markets},
    }
    month = window["start"][:7]
    # Labels are never passed into replay. These clocks are the signals, not the fills.
    regimes = {t: broad_state(closes, t, lookback=20, high_vol=.03) for t in range(start, end + 1, DAY)}
    result = {"month": month, "hours": (end - start) // HOUR, "coverage": coverage,
              "down_days": {k: sum(v["trend"] == "down" and v["volatility"] == k
                                   for v in regimes.values()) for k in LEVELS},
              "daily_states": regimes, "cases": {}, "status": "reconciled"}
    for name, channels in variants.items():
        result["cases"][name] = {}
        for cost, slip in plan["slippage_pct_per_side"].items():
            report = engine.replay(markets, channels, start, end, plan, MODE, slip)
            audit = audit_case(report, markets, volumes, plan, MODE, slip / 100)
            trades = decompose(report, closes, regimes)
            if audit["zero_liquidity_fills"] or report["minimum_perp_initial_collateral_fraction"] <= 0:
                raise ValueError("Unverified fills or exhausted collateral")
            if name == "cash" and (trades or report["net_usdt"] or report["max_drawdown_pct"]):
                raise ValueError("Cash benchmark changed")
            if name.startswith("static_") and (
                    {t["symbol"] for t in trades} != set(markets) or len(trades) != len(markets)
                    or any(t["side"] != name[7:] or t["entry_s"] != start + HOUR for t in trades)):
                raise ValueError("Unexpected static benchmark entries")
            for t in trades:
                t.update(month=month, decision_s=t["entry_s"] - HOUR)
                if t["decision_s"] != t["entry_regime"]["asof_s"]:
                    raise ValueError("Decision does not match the completed UTC day")
            result["cases"][name][cost] = {**report, "audit": audit, "trades": trades,
                "over_drawdown_flag": report["max_drawdown_pct"] > plan["gate"]["drawdown_flag_pct"]}
    return result


def evaluate(root):
    plan = protocol(root)
    counts = gather(root, online=False)
    windows = []
    for window in plan["windows"]:
        try:
            row = replay_month(root, window, plan)
        except (ValueError, OSError, KeyError) as exc:
            row = {"month": window["start"][:7], "status": "unverified", "error": str(exc)}
        windows.append(row)
    eligible = [w for w in windows if w["status"] == "reconciled"]
    groups, matches = {}, {}
    for cost in COSTS:
        all_trades = [t for w in eligible for t in w["cases"]["original"][cost]["trades"]]
        shorts = list(filter(down_short, all_trades))
        groups[cost] = {level: describe([t for t in shorts if t["entry_regime"]["volatility"] == level])
                        for level in LEVELS}
        matches[cost] = match_trades(shorts)
    verdict = assess(matches, plan["gate"], len(eligible) == len(plan["windows"]))
    return {"protocol_sha256": LOCK, "script_sha256": digest(Path(__file__).read_bytes()),
            "archives": counts, "manifests": {folder: digest((root / folder / "data-manifest.json").read_bytes())
                                               for folder in counts},
            "windows": windows, "observed_groups": groups, "matched": matches, "assessment": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    result = evaluate(ROOT)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False, ensure_ascii=False)
    print([(w["month"], w["status"], w.get("error", "")) for w in result["windows"]])
    print(json.dumps(result["assessment"], ensure_ascii=False)[:1000])


if __name__ == "__main__":
    main()
