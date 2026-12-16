"""Record pre-fill weekly paper decisions against closed public daily archives only."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts import research_weekly_spot as research
from scripts.fetch_weekly_pilot import fetch
from scripts.research_weekly_spot import (
    ARMS, COSTS, DATA, DAY, PLAN_HASH, classify, fingerprint, load_plan, make_order,
    no_network, order_days, sha, simulate, transact, verified_bars,
)

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "dec12-weekly-spot"
SCORE_HASH = "1b7e4899fa3547377c6885749daafc79a6bff0a3a829a5efa698d9f523ce0754"


def now():
    return datetime.now(UTC)


def bound(day):
    return datetime.combine(day, datetime.min.time(), UTC)


def limits(plan):
    f = plan["forward"]
    start, end = map(date.fromisoformat, (f["start"], f["end"]))
    if (end - start).days != f["days"]:
        raise ValueError("Invalid forward horizon")
    return start, end


def approved(root):
    plan = load_plan(root / "frozen-plan.json")
    raw = (root / "results.json").read_bytes()
    if sha(raw) != SCORE_HASH:
        raise ValueError("Historical evidence changed")
    scores = json.loads(raw)
    if (not scores["eligible_for_forward"] or scores["protocol_sha256"] != PLAN_HASH
            or scores["model_sha256"] != fingerprint(scores["model"])
            or scores["source_sha256"] != sha(Path(research.__file__).read_bytes())
            or scores["manifest_sha256"] != sha((root / "market/data-manifest.json").read_bytes())):
        raise ValueError("Historical candidate or admission evidence changed")
    return plan, scores


def read_daily(market, plan, last_close):
    """Return the closed tape and the hashes and receipt times of every input."""
    first, end = limits(plan)
    if last_close > end:
        raise ValueError("Input beyond horizon")
    bars = {s: {} for s in plan["assets"]}
    receipts = {}
    opened = first - (max(plan["lookback_days"]) + plan["lag_days"] + 1) * DAY
    while opened < last_close:
        for s in bars:
            name = f"{s}-1d-{opened}.zip"
            path = market / name
            receipt = json.loads(path.with_suffix(".zip.receipt.json").read_bytes())
            stamp = datetime.fromisoformat(receipt["received_utc"])
            if (receipt["url"] != f"{DATA}/daily/klines/{s}/1d/{name}"
                    or stamp.tzinfo is None or stamp < bound(opened + DAY) or stamp > now()):
                raise ValueError(f"Unverifiable daily source/time: {name}")
            items = verified_bars(path, s, str(opened), receipt["sha256"])
            bars[s].update(items)
            receipts[name] = (opened + DAY, stamp, fingerprint(receipt))
        opened += DAY
    return bars, receipts


def source_proof(receipts, cutoff, latest):
    hashes = {}
    for name, (ended, stamp, digest) in receipts.items():
        if ended <= cutoff:
            if stamp > latest:
                raise ValueError("Archive arrived after the recorded decision")
            hashes[name] = digest
    return {"archives": len(hashes), "sha256": fingerprint(hashes)}


def orders_at(tape, plan, model, target):
    """Rebuild previous fills to get exact inventory. No current-day candle is needed."""
    start, end = limits(plan)
    orders = {}
    for arm in ARMS:
        if arm == "cash" or (arm == "buy_hold" and target != start):
            continue
        orders[arm] = {}
        for scenario in COSTS:
            cash = plan["initial_usdt"]
            pos = dict.fromkeys(plan["assets"], 0.0)
            for d in order_days(start, end, plan):
                order = make_order(tape, plan, model, arm, d, cash, pos)
                if d == target:
                    orders[arm][scenario] = order
                    break
                qty = {s: v["quantity"] for s, v in order["signals"].items()}
                cash = transact(tape, cash, pos, qty, d + DAY, plan["fee_bps"] / 10000,
                                plan["slip_bps"][scenario] / 10000, [], plan)
            else:
                raise ValueError("Unscheduled decision")
    return orders


def packet(tape, receipts, plan, model, d, stamp, previous):
    if not bound(d) <= stamp < bound(d + DAY):
        raise ValueError("Outside the pre-fill recording window")
    cutoff = d - plan["lag_days"] * DAY
    return {"decision": str(d), "recorded_utc": stamp.isoformat(), "parent": previous,
            "as_of": str(cutoff), "feed": source_proof(receipts, cutoff, stamp),
            "orders": orders_at(tape, plan, model, d), "historical_sha256": SCORE_HASH,
            "runner_sha256": sha(Path(__file__).read_bytes())}


def write_once(path, payload):
    # Publish a complete, flushed packet without replacing another invocation's record.
    pending = NamedTemporaryFile(dir=path.parent, prefix=".pilot-", suffix=".pending", delete=False)
    try:
        with pending:
            pending.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode())
            pending.flush()
            os.fsync(pending.fileno())
        if os.name == "nt":
            os.rename(pending.name, path)  # On Windows rename refuses an existing destination.
        else:
            os.link(pending.name, path)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def check_records(folder, plan, model, tape, receipts, clock):
    start, end = limits(plan)
    schedule = list(order_days(start, end, plan))
    files = sorted(folder.glob("decision-*.json"))
    names = [f"decision-{d}.json" for d in schedule[:len(files)]]
    if [f.name for f in files] != names:
        raise ValueError("Unexpected records or hole in the decision sequence")
    records, parent = [], SCORE_HASH
    for path, d in zip(files, schedule):
        row = json.loads(path.read_bytes())
        stamp = datetime.fromisoformat(row["recorded_utc"])
        saved = datetime.fromtimestamp(path.stat().st_mtime, UTC)
        if stamp > clock or not bound(d) <= saved < bound(d + DAY):
            raise ValueError("Recorded decision cannot be verified before fill")
        expected = packet(tape, receipts, plan, model, d, stamp, parent)
        if fingerprint(row) != fingerprint(expected):
            raise ValueError("Input, model, decision or chain mismatch")
        records.append(row)
        parent = fingerprint(row)
    if len(files) < len(schedule) and clock >= bound(schedule[len(files)] + DAY):
        raise ValueError("Missed a required decision. Backdating is forbidden.")
    return records


def final_score(tape, plan, model, records, historical_summary):
    first, end = limits(plan)
    if [r["decision"] for r in records] != [str(d) for d in order_days(first, end, plan)]:
        raise ValueError("Incomplete forward record set")
    cases = {}
    for arm in ARMS:
        cases[arm] = {}
        for cost in COSTS:
            observed = {r["decision"]: r["orders"][arm][cost] for r in records if arm in r["orders"]}
            run = simulate(tape, plan, model, first, end, arm, cost, observed=observed)
            if [v["decision"] for v in run["decisions"]] != list(observed):
                raise ValueError("Unexpected decision count")
            cases[arm][cost] = run
    tests = {}
    for arm in ("rules", "local_ml"):
        tests[arm] = all(
            historical_summary[arm][c]["passed"]
            and cases[arm][c]["net_usdt"] > 0
            and cases[arm][c]["max_drawdown_pct"] <= plan["max_drawdown_pct"]
            and cases[arm][c]["round_trips"] >= plan["forward"]["min_round_trips"]
            for c in COSTS)
    better_return = all(summary["local_ml"][c]["net_usdt"] > summary["rules"][c]["net_usdt"]
                        for c in COSTS for summary in (historical_summary, cases))
    lower_risk = all(
        historical_summary["local_ml"][c]["chained_dd_pct"] < historical_summary["rules"][c]["chained_dd_pct"]
        and cases["local_ml"][c]["max_drawdown_pct"] < cases["rules"][c]["max_drawdown_pct"]
        for c in COSTS)
    return {"historical_sha256": SCORE_HASH, "last_decision_sha256": fingerprint(records[-1]),
            "regime": classify(tape, first, end), "cases": cases, "passed": tests,
            "primary_passed": tests["rules"],
            "model_increment": all(tests.values()) and (better_return or lower_risk)}


def run(root, download=False):
    plan, scores = approved(root)
    folder = root / "forward"
    first, end = limits(plan)
    clock = now()
    due = list(order_days(first, end, plan))
    eligible = [d for d in due if d <= clock.date()]
    cutoff = (eligible[-1] if eligible else first) - plan["lag_days"] * DAY
    if clock.date() >= end:
        cutoff = end
    if any(clock >= bound(d + DAY) and not (folder / f"decision-{d}.json").is_file() for d in due):
        raise ValueError("Missed a required decision. Backdating is forbidden.")
    market = folder / "market"
    if download:
        start = first - (max(plan["lookback_days"]) + plan["lag_days"] + 1) * DAY
        fetch(market, plan["assets"], start, cutoff - DAY)
    tape, receipts = read_daily(market, plan, cutoff)
    records = check_records(folder, plan, scores["model"], tape, receipts, now())
    if len(records) < len(eligible):
        d = due[len(records)]
        prior = fingerprint(records[-1]) if records else SCORE_HASH
        observation = packet(tape, receipts, plan, scores["model"], d, now(), prior)
        write_once(folder / f"decision-{d}.json", observation)
        records = check_records(folder, plan, scores["model"], tape, receipts, now())
    if clock.date() < end:
        return {"status": "WAITING" if not records else "OBSERVING", "recorded": len(records),
                "required": len(due), "next_utc": str(due[len(records)] if len(records) < len(due) else end),
                "closed_through": str(cutoff), "verified_archives": len(receipts)}
    result = final_score(tape, plan, scores["model"], records, scores["summary"])
    result["feed"] = source_proof(receipts, end, now())
    path = folder / "final.json"
    if not path.exists():
        write_once(path, result)
    if fingerprint(json.loads(path.read_bytes())) != fingerprint(result):
        raise ValueError("Forward accounting changed on replay")
    return {"status": "SCORED", "primary_passed": result["primary_passed"],
            "model_increment": result["model_increment"], "result": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch only historical daily spot archives")
    args = parser.parse_args()
    if not args.fetch:
        sys.addaudithook(no_network)
    print(json.dumps(run(ROOT, args.fetch), indent=2))


if __name__ == "__main__":
    main()
