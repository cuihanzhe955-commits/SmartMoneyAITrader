"""Offline paper replay of pre-expiry USD-M dated-futures basis convergence."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from scripts.research_daily_paper import DAY, HOUR, digest, no_network, utc
from scripts.research_meme_holdouts import audit_case, trade_volume
from scripts.research_meme_modes import (
    PRICE_KINDS, Ledger, Market, closed_bar, expected_url, read_rows, verified_archive,
)


MODES = ("basis_trigger", "paired_hold", "spot_hold", "cash")
BASIS_COMPARISON_EPSILON_PCT = 1e-10


def clock(expiry, plan):
    end = utc(expiry)
    return (
        end - plan["eligibility_starts_days_before"] * DAY,
        end - plan["last_entry_signal_days_before"] * DAY,
        end - plan["mandatory_flat_hours_before_expiry"] * HOUR,
    )


def read_window(directory, records, expiry, plan):
    start, _, end = clock(expiry, plan)
    expected = set(range(start - 23 * HOUR, end + HOUR, HOUR))
    # Archive month is the UTC month at the hourly bar's opening timestamp.
    months = sorted({datetime.fromtimestamp(t - HOUR, UTC).strftime("%Y-%m") for t in expected})
    exp_suffix = datetime.fromtimestamp(utc(expiry), UTC).strftime("%y%m%d")
    markets, volumes, proofs = {}, {}, {}
    for symbol in plan["assets"]:
        instrument = {"spot": f"{symbol}USDT", "perp": f"{symbol}USDT_{exp_suffix}"}
        bars = {kind: {} for kind in PRICE_KINDS}
        for kind in PRICE_KINDS:
            for month in months:
                record = records[expiry, symbol, kind, month]
                url = expected_url(instrument, kind, month)
                path = verified_archive(directory, record, url)
                claim, name = path.with_suffix(".zip.CHECKSUM").read_text(encoding="ascii").split()
                if claim.lower() != record["sha256"].lower() or name.lstrip("*") != path.name:
                    raise ValueError(f"Wrong publisher checksum record: {path.name}")
                proofs[url] = record["sha256"]
                for row in read_rows(path):
                    t, bar = closed_bar(row, 1)
                    if t not in expected:
                        continue
                    if t in bars[kind]:
                        raise ValueError(f"Duplicate {symbol} {kind} hourly bar: {t}")
                    bars[kind][t] = bar
                    if kind != "mark":
                        volumes[symbol, kind, t] = trade_volume(row)
            if set(bars[kind]) != expected:
                missing = sorted(expected - bars[kind].keys())
                raise ValueError(f"Missing {symbol} {kind} hourly bars: {len(missing)}, first {missing[0]}")
        markets[symbol] = Market(bars, ())
    return markets, volumes, proofs


def basis_pct(market, timestamp):
    bars = market.bars
    return 100 * (bars["perp"][timestamp][2] / bars["spot"][timestamp][2] - 1)


def has_liquidity(volumes, symbol, instruments, timestamp, minimum):
    # The signal is evaluated immediately after this hour's bars become known.
    hours = range(timestamp - 23 * HOUR, timestamp + HOUR, HOUR)
    return all(sum(volumes[symbol, kind, hour].quote for hour in hours) >= minimum
               for kind in instruments)


def replay(markets, volumes, expiry, plan, mode, slip):
    start, last_enter, end = clock(expiry, plan)
    paired = mode in ("basis_trigger", "paired_hold")
    order_mode = "hedged_hold" if paired else "spot_long"
    instruments = ("spot", "perp") if paired else ("spot",)
    ledger = Ledger(plan["initial_usdt"],
                    {kind: pct / 100 for kind, pct in plan["cost_pct_per_side"].items()},
                    slip / 100)
    path, decisions, pending, entered = [], [], {}, set()
    for t in range(start, end + HOUR, HOUR):
        nav = ledger.estimate_equity(markets, t, check_intra_hour=t > start)
        for symbol, direction in sorted(pending.items(), key=lambda item: item[1]):
            size = min(nav * plan["allocation_per_pair_pct_nav"] / 100, ledger.cash)
            if direction == 1 and size <= 0:
                raise ValueError("Paired entry exceeds available paper cash")
            ledger.order(markets[symbol], symbol, t, order_mode, direction, size,
                         "next_hour_entry" if direction else "next_hour_exit")
            if direction == 1:
                entered.add(symbol)
        pending.clear()
        if t != end and mode != "cash":
            for symbol, market in markets.items():
                basis = basis_pct(market, t) if paired else 0.0
                if symbol in ledger.positions:
                    compresses = basis <= plan["exit_basis_pct"] + BASIS_COMPARISON_EPSILON_PCT
                    if t == end - HOUR or (mode == "basis_trigger" and compresses):
                        pending[symbol] = 0
                elif t <= last_enter and symbol not in entered:
                    eligible = (mode != "basis_trigger"
                                or basis >= plan["entry_basis_pct"] - BASIS_COMPARISON_EPSILON_PCT)
                    if eligible and has_liquidity(volumes, symbol, instruments, t,
                                                  plan["min_previous_24h_quote_each_leg_usdt"]):
                        pending[symbol] = 1
                if symbol in pending:
                    decisions.append({"t": t, "symbol": symbol, "direction": pending[symbol],
                                      "basis_pct": basis, "fill_due": t + HOUR})
        path.append({"t": t, "nav_usdt": ledger.estimate_equity(markets, t),
                     "open_positions": len(ledger.positions)})
    result = ledger.summarize(sum(point["open_positions"] > 0 for point in path))
    audit = audit_case(result, markets, volumes, plan, order_mode, slip / 100)
    inside_caps = (audit["zero_liquidity_fills"] == 0
                   and (audit["max_fill_to_hour_quote_pct"] or 0) <= plan["max_fill_to_fill_hour_quote_pct"])
    return {**result, "verified_liquidity_proxy": inside_caps, "audit": audit,
            "decisions": decisions, "equity": path}


def economic_checks(windows, plan, scenario):
    results = [window["cases"]["basis_trigger"][scenario] for window in windows
               if window["status"] == "reconciled"]
    net = sum(r["net_usdt"] for r in results)
    checks = {"covered_quarters": len(results), "net_usdt": net,
              "traded_quarters": sum(r["fills"] >= 4 for r in results),
              "profitable_quarters": sum(r["net_usdt"] > 0 for r in results)}
    checks["passed"] = (len(results) == len(plan["evaluation_expiry_utc"])
                        and net > 0
                        and checks["traded_quarters"] >= plan["minimum_traded_quarters"]
                        and checks["profitable_quarters"] >= plan["minimum_profitable_quarters"]
                        and all(r["verified_liquidity_proxy"]
                                and r["max_drawdown_pct"] <= plan["max_drawdown_pct"]
                                and r["minimum_perp_initial_collateral_fraction"]
                                >= plan["min_derivative_collateral_fraction"] for r in results))
    return checks


def evaluate(plan_bytes, directory):
    plan = json.loads(plan_bytes)
    raw = (directory / "data-manifest.json").read_bytes()
    entries = json.loads(raw)
    records = {(r["expiry"], r["symbol"], r["kind"], r["month"]): r for r in entries}
    if len(records) != len(entries):
        raise ValueError("Duplicated archive manifest locator")
    output = []
    for expiry in plan["evaluation_expiry_utc"]:
        try:
            markets, volumes, proofs = read_window(directory, records, expiry, plan)
            cases = {mode: {name: replay(markets, volumes, expiry, plan, mode, slip)
                            for name, slip in plan["slippage_pct_per_side"].items()} for mode in MODES}
        except (KeyError, OSError, ValueError) as exc:
            output.append({"expiry_utc": expiry, "status": "unverified", "reason": str(exc)})
        else:
            start, last_entry, end = clock(expiry, plan)
            output.append({"expiry_utc": expiry, "status": "reconciled",
                           "sources": proofs, "cases": cases,
                           "start_s": start, "last_entry_signal_s": last_entry, "end_s": end,
                           "underlying_returns": {s: market.bars["spot"][end][2] /
                                                  market.bars["spot"][start][2] - 1
                                                  for s, market in markets.items()}})
    return {"plan_sha256": digest(plan_bytes), "manifest_sha256": digest(raw),
            "source_sha256": digest(Path(__file__).read_bytes()), "windows": output,
            "historical_gate": {name: economic_checks(output, plan, name)
                                for name in plan["slippage_pct_per_side"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    report = evaluate(args.plan.read_bytes(), args.archive_dir)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
