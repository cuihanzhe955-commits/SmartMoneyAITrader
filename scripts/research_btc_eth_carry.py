"""Frozen BTC/ETH spot-perpetual carry evaluation from official historical archives."""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from scripts import research_meme_modes as baseline
from scripts.research_daily_paper import HOUR, no_network, utc
from scripts.research_meme_holdouts import run, verify_amount


STUDY_MODES = ("spot_perp_hedge", "hedged_hold")
ENTRY_RATE = .0001


def previous_funding(events, cutoff_ms):
    raw_times = [raw for _, raw, _ in events]
    i = bisect.bisect_right(raw_times, cutoff_ms) - 1
    if i < 0:
        raise ValueError("No published funding observation at the decision clock")
    _, raw, rate = events[i]
    return {"raw_settlement_ms": raw, "rate": rate}


def audit_hedge(fills, markets, mode):
    """Reconstruct paired basis and confirm the signal only used settled rates."""
    grouped = defaultdict(dict)
    for item in fills:
        if item["event"] != "fill":
            continue
        group = grouped[item["t"], item["symbol"]]
        instrument = item["instrument"]
        if instrument in group:
            raise ValueError("More than one fill of a hedge leg at the same time")
        group[instrument] = item

    open_pairs, pairs = {}, []
    for (ts, symbol), group in sorted(grouped.items()):
        if set(group) != {"spot", "perp"}:
            raise ValueError("Missing a hedge leg")
        spot, perp = group["spot"], group["perp"]
        qty = spot["quantity"]
        verify_amount(qty, -perp["quantity"], "equal base amount")
        if spot["reason"] != perp["reason"]:
            raise ValueError("Hedge legs disagree on the execution trigger")
        basis = perp["reference"] - spot["reference"]
        fees = spot["fee"] + perp["fee"]
        slip = abs(qty) * (abs(spot["execution"] - spot["reference"]) +
                           abs(perp["execution"] - perp["reference"]))
        decision_ms = (ts - HOUR) * 1000
        point = {"time_s": ts, "qty": qty, "basis": basis, "fees_usdt": fees,
                 "slippage_usdt": slip, "spot_close": spot["reference"],
                 "perp_close": perp["reference"], "basis_bps": 10_000 * basis / spot["reference"],
                 "reason": spot["reason"]}
        opening = open_pairs.pop(symbol, None)
        forced = spot["reason"] == "预定窗口收盘"
        if mode == "spot_perp_hedge" and not forced:
            known = previous_funding(markets[symbol].funding, decision_ms)
            if (opening is None and known["rate"] <= ENTRY_RATE) or (opening and known["rate"] > 0):
                raise ValueError("Rate trigger disagrees with the last observation known at decision")
            point.update(decision_ms=decision_ms, **known)

        if opening is None:
            if qty <= 0 or forced:
                raise ValueError("Hedge must begin with long spot against short perp")
            open_pairs[symbol] = point
            continue
        verify_amount(qty, -opening["qty"], "matched exit quantity")
        pairs.append({"symbol": symbol, "entry": opening, "exit": point,
                      "basis_pnl_usdt": opening["qty"] * (opening["basis"] - basis)})

    if open_pairs:
        raise ValueError("Unclosed paired position")
    return pairs


def evaluate(plan_path):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if tuple(plan["study_modes"]) != STUDY_MODES:
        raise ValueError("Unexpected candidate list")
    result = run(plan_path, modes=STUDY_MODES)
    for window in result["windows"]:
        window["cash_reference"] = {"net_usdt": 0, "drawdown_pct": 0, "fills": 0}
        if window["status"] != "replayed":
            continue
        setup = window["coverage"]["planned"]
        end = window["coverage"]["verified_through_s"]
        month_end = datetime.fromtimestamp(end, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        markets, _ = baseline.load_markets(plan_path.parent / setup["market"], plan["assets"],
                                           utc(setup["warmup"]), end,
                                           baseline.month_keys(setup["warmup"], month_end))
        start_ms = utc(setup["start"]) * 1000
        window["funding_evidence"] = {
            symbol: [
                {"modeled_ms": effective, "raw_settlement_ms": raw, "rate": rate}
                for effective, raw, rate in market.funding if start_ms < raw <= end * 1000
            ]
            for symbol, market in markets.items()
        }
        for mode, cases in window["modes"].items():
            for case in cases.values():
                if case["status"] != "reconciled":
                    continue
                pairs = audit_hedge(case["ledger"], markets, mode)
                basis = sum(pair["basis_pnl_usdt"] for pair in pairs)
                cost = case["fees_usdt"] + case["slippage_usdt"]
                verify_amount(case["gross_price_usdt"], basis, "paired close-to-close basis")
                verify_amount(case["net_usdt"], basis + case["funding_usdt"] - cost, "paired net")
                case.update(round_trips=pairs, basis_pnl_usdt=basis, total_execution_cost_usdt=cost,
                            funding_needed_to_break_even_usdt=cost - basis)

    candidates = [case for w in result["windows"]
                  for case in w["modes"].get("spot_perp_hedge", {}).values()]
    fully_verified = len(candidates) == 2 * len(plan["evaluation_utc"]) and all(
        case["status"] == "reconciled" for case in candidates
    )
    passes = fully_verified and all(
        case["round_trips"] and case["net_usdt"] > 0 and case["max_drawdown_pct"] <= 8
        for case in candidates
    )
    result["candidate_decision"] = ("passes_frozen_model_gate" if passes else
                                    "rejected_in_frozen_model" if fully_verified else
                                    "unverified_archive_or_execution_evidence")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    result = evaluate(args.plan)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
