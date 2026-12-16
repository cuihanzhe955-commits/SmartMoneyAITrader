"""Offline cross-check and post-score attribution. Never fit/select a strategy here."""
from collections import defaultdict
from datetime import date
import json
import math
import sys

from scripts.audit_staged_weekly import audit, same
from scripts.research_weekly_spot import DAY, no_network, sha
from scripts.weekly_blind_archive import DIR, json_bytes, locked, read, record
from scripts.weekly_payoff_data import ROOT, protocol, read_flow


def exposures(run, tape, start):
    """Reconstruct dollar-days, P/L and calendar-block P/L by instrument."""
    last = start
    trades = defaultdict(list)
    for trade in run["ledger"]:
        trades[trade["day"]].append(trade)
    units = dict.fromkeys(tape, 0.)
    days = dict.fromkeys(tape, 0.)
    pnl = dict.fromkeys(tape, 0.)
    blocks = defaultdict(float)
    for mark in run["equity"]:
        today = date.fromisoformat(mark["day"])
        if today != last + DAY:
            raise ValueError("Exposure gap")
        week = str(start + ((last-start).days//7)*7*DAY)
        for symbol, q in units.items():
            px = tape[symbol]
            days[symbol] += q * px[last].close
            gain = q * (px[today].close - px[last].close)
            pnl[symbol] += gain
            blocks[week] += gain
        for trade in trades.pop(mark["day"], []):
            s = trade["symbol"]
            units[s] += trade["units"]
            charge = trade["fee"] + trade["slippage"]
            pnl[s] -= charge
            blocks[week] -= charge
        same(10000. + sum(pnl.values()), mark["nav"])
        last = today
    if trades or any(abs(q)>1e-9 for q in units.values()):
        raise ValueError("Unmatched attribution")
    same(sum(pnl.values()), run["net_usdt"])
    return days, pnl, blocks


def explain(arms, tape, start):
    # Retrospective attribution only. Multipliers use full-period capital-days.
    x, pnl, blocks = exposures(arms["enriched"], tape, start)
    h, half, ref = exposures(arms["half"], tape, start)
    delta = {day: v-ref[day] for day,v in blocks.items()}
    best = max(delta, key=delta.get)
    total = sum(delta.values())
    same(total, arms["enriched"]["net_usdt"] - arms["half"]["net_usdt"])
    ratios = {s:x[s]/h[s] if h[s] else None for s in tape}
    scaled = sum(half[s]*ratios[s] for s in tape) if None not in ratios.values() else None
    return dict(asset_days_ratio=ratios, by_asset_net=pnl, half_by_asset_net=half,
                scaled_half_net=scaled, residual=sum(pnl.values())-scaled if scaled is not None else None,
                delta_vs_half=total, best_block_start=best, best_block_delta=delta[best],
                delta_without_best=total-delta[best])


def check(book, tape, spec):
    counts = dict(ledgers=0, fills=0)
    invalid, breakdown = [], {}
    rates = spec["costs_per_side_bps"]
    continuous = book["continuous"]
    for g in [continuous, *book["quarters"]]:
        start, end = map(date.fromisoformat, (g["start"], g["end"]))
        if set(g["cases"]) != set(rates):
            raise ValueError("Missing scenario")
        for case, arms in g["cases"].items():
            if set(arms) != set(continuous["cases"]["stress"]):
                raise ValueError("Missing control")
            for arm, row in arms.items():
                if row["valid"]:
                    counts["fills"] += audit(row,tape,start,end,rates[case])
                    counts["ledgers"] += 1
                else:
                    invalid.append([g["start"],case,arm,row["reason"]])
            if g is continuous and all(arms[a]["valid"] for a in ("half","enriched")):
                breakdown[case] = explain(arms,tape,start)
    return dict(**counts, invalid=invalid, continuous=breakdown)


def verify():
    _, btc, alts, holes = read()
    if holes:
        raise ValueError("Incomplete source")
    flow = read_flow()
    raw = [(root/"results.json").read_bytes() for root in (DIR, ROOT)]
    forest, payoff = map(json.loads, raw)
    groups = protocol()["groups"]
    if [r["assets"] for r in payoff["books"]] != groups:
        raise ValueError("Unexpected cohort")
    result = {key:check(forest[key], tape, locked()) for key,tape in (("primary",btc), ("transfer",alts))}
    for group,book in zip(groups,payoff["books"],strict=True):
        result["+".join(group)] = check(book,{s:flow[s] for s in group},protocol())
    return dict(input_results_sha256=list(map(sha,raw)),checks=result)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    report = verify()
    record(ROOT/"cross-check.json",json_bytes(report))
    for key, item in report["checks"].items():
        print(key, item["ledgers"],item["fills"],len(item["invalid"]),item["continuous"]["stress"])
