"""Offline, fixed-window spot and perpetual carry using published funding."""
from __future__ import annotations

import argparse
import json
import sys
from bisect import bisect_right
from datetime import UTC, datetime
from pathlib import Path

from scripts.research_daily_paper import DAY, HOUR, digest, no_network, utc
from scripts.research_meme_holdouts import audit_case, inspect_window
from scripts.research_meme_modes import Ledger, load_markets, month_keys


MODES = ("trailing_funding_carry", "held_pair", "spot_hold", "cash")
MILLIS = 1000


def utc_stamp(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def funding_screen(funding, timestamp, plan):
    day_ms = DAY * MILLIS
    cutoff = timestamp * MILLIS
    interval = plan["lookback_days"] * day_ms // 3
    blocks = [0.0, 0.0, 0.0]
    for _, received, rate in funding:
        age = cutoff - received
        if 0 <= age < 3 * interval:
            blocks[age // interval] += rate
    projection = 100 * sum(blocks) * plan["projection_multiplier"]
    positive_blocks = sum(r > 0 for r in blocks)
    return {"blocks_pct": [r * 100 for r in blocks], "projection_pct": projection,
            "positive_blocks": positive_blocks,
            "passes": projection > plan["funding_hurdle_pct_leg"]
            and positive_blocks >= plan["min_positive_funding_blocks"]}


def trade_ready(volumes, symbol, paired, timestamp, minimum):
    recent = range(timestamp - 23 * HOUR, timestamp + HOUR, HOUR)
    return all(sum(volumes[symbol, kind, t].quote for t in recent) >= minimum
               for kind in (("spot", "perp") if paired else ("spot",)))


def replay(markets, volumes, start, end, plan, mode, slippage):
    account = Ledger(plan["initial_usdt"],
                     {k: v / 100 for k, v in plan["cost_pct_per_side"].items()},
                     slippage / 100)
    paired = mode in ("trailing_funding_carry", "held_pair")
    order_mode = "hedged_hold" if paired else "spot_long"
    screen = {symbol: funding_screen(market.funding, start, plan)
              for symbol, market in markets.items()}
    pending_entries = [symbol for symbol in markets if mode != "cash"
                       and (mode != "trailing_funding_carry" or screen[symbol]["passes"])
                       and trade_ready(volumes, symbol, paired, start, plan["minimum_quote_24h_usdt"])]
    scheduled = {s: bisect_right([event[0] for event in m.funding], start * MILLIS)
                 for s, m in markets.items()}
    pending_exit, path, collateral_hours = set(), [], 0.0
    for t in range(start, end + HOUR, HOUR):
        if t > start:
            for symbol, market in markets.items():
                at = scheduled[symbol]
                while at < len(market.funding) and market.funding[at][0] <= t * MILLIS:
                    effective, observed, rate = market.funding[at]
                    account.apply_funding(market, symbol, effective, observed, rate)
                    at += 1
                scheduled[symbol] = at
        nav = account.estimate_equity(markets, t, check_intra_hour=t > start)
        if t == start + HOUR:
            for symbol in pending_entries:
                allocation = min(nav * plan["allocation_per_pair_pct_nav"] / 100, account.cash)
                if allocation <= 0:
                    raise ValueError(f"Budget unavailable for {symbol} entry")
                account.order(markets[symbol], symbol, t, order_mode, 1, allocation, "window_open")
        if t == end:
            pending_exit.update(account.positions)
        for symbol in sorted(pending_exit):
            account.order(markets[symbol], symbol, t, order_mode, 0, 0,
                          "window_close" if t == end else "collateral_stop")
        pending_exit.clear()
        if t < end:
            for symbol, legs in account.positions.items():
                collateral_hours += sum(leg.collateral for leg in legs)
                if paired:
                    derivative = next(leg for leg in legs if leg.kind == "perp")
                    mark = markets[symbol].bars["mark"][t][2]
                    ratio = 1 + derivative.quantity * (mark - derivative.entry) / derivative.collateral
                    if ratio <= plan["collateral_exit_fraction"]:
                        pending_exit.add(symbol)
        path.append({"t": t, "nav_usdt": account.estimate_equity(markets, t),
                     "open_positions": len(account.positions)})
    summary = account.summarize(sum(row["open_positions"] > 0 for row in path))
    audit = audit_case(summary, markets, volumes, plan, order_mode, slippage / 100)
    charge = collateral_hours * plan["opportunity_cost_apr_pct"] / 100 / (365 * 24)
    liquid = audit["zero_liquidity_fills"] == 0 and (audit["max_fill_to_hour_quote_pct"] or 0) <= (
        plan["maximum_hour_participation_pct"])
    return {**summary, "verified_liquidity_proxy": liquid, "funding_screen": screen,
            "used_capital_usdt_hours": collateral_hours, "opportunity_charge_usdt": charge,
            "net_after_opportunity_usdt": summary["net_usdt"] - charge, "audit": audit, "equity": path}


def gate_check(windows, plan, scenario):
    cases = [w["cases"]["trailing_funding_carry"][scenario] for w in windows
             if w["status"] == "reconciled"]
    tally = {"covered_windows": len(cases), "net_usdt": sum(c["net_usdt"] for c in cases),
             "net_after_opportunity_usdt": sum(c["net_after_opportunity_usdt"] for c in cases),
             "traded_windows": sum(c["fills"] >= 4 for c in cases),
             "profitable_windows": sum(c["net_usdt"] > 0 for c in cases)}
    tally["passed"] = (len(cases) == len(plan["evaluation_utc"]) and tally["net_usdt"] > 0
                       and tally["net_after_opportunity_usdt"] > 0
                       and tally["traded_windows"] >= plan["minimum_traded_windows"]
                       and tally["profitable_windows"] >= plan["minimum_positive_windows"]
                       and all(c["verified_liquidity_proxy"]
                               and c["max_drawdown_pct"] <= plan["drawdown_cap_pct"]
                               and c["minimum_perp_initial_collateral_fraction"]
                               >= plan["minimum_adverse_collateral_fraction"] for c in cases))
    return tally


def evaluate(plan_path):
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    windows = []
    for setup in plan["evaluation_utc"]:
        warmup, start, original_end = (utc(setup[k]) for k in ("warmup", "start", "end"))
        end = original_end - HOUR
        strict = {**setup, "end": utc_stamp(end)}
        directory = plan_path.parent / setup["market"]
        result = {"planned": setup, "strict_end_utc": strict["end"], "status": "unverified"}
        try:
            coverage, volumes, verified_end = inspect_window(directory, plan["assets"], strict)
            result["coverage"] = coverage
            if verified_end != end:
                raise ValueError("Required window coverage was incomplete")
            if start - warmup < plan["lookback_days"] * DAY:
                raise ValueError("Incomplete required funding warmup")
            markets, proofs = load_markets(directory, plan["assets"], warmup, end,
                                           month_keys(setup["warmup"], strict["end"]))
            result["sources"] = proofs
            result["cases"] = {mode: {
                scenario: replay(markets, volumes, start, end, plan, mode, slip)
                for scenario, slip in plan["slippage_pct_per_side"].items()} for mode in MODES}
        except (KeyError, OSError, ValueError) as exc:
            result["reason"] = str(exc)
        else:
            result["status"] = "reconciled"
        windows.append(result)
    return {"plan_sha256": digest(raw), "source_sha256": digest(Path(__file__).read_bytes()),
            "windows": windows, "historical_gate": {
                name: gate_check(windows, plan, name) for name in plan["slippage_pct_per_side"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    result = evaluate(args.plan)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
