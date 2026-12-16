"""Calendar and continuous-holding checks. Never selects a strategy or edits the pilot."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from scripts.fetch_weekly_spot import acquire
from scripts.observe_weekly_spot import SCORE_HASH, approved
from scripts.research_weekly_spot import (
    ARMS, COSTS, classify, load_history, no_network, sha, simulate, summarize,
)

LOCK = "dd879d1a6228da88f9c182adf3d334153e83bc25fc84c8ff4417b7ab668fd333"


def quarters():
    return [date(year, month, 1) for year in range(2022, 2027) for month in (1, 4, 7, 10)
            if date(2022, 4, 1) <= date(year, month, 1) <= date(2026, 10, 1)]


def supplement(root, out, plan):
    known = {(r["symbol"], r["month"]) for r in json.loads((root / "market/data-manifest.json").read_bytes())}
    jobs = [(symbol, date(year, month, 1)) for year in range(2022, 2027)
            for month in range(1, 13) for symbol in plan["assets"]
            if date(2022, 4, 1) <= date(year, month, 1) < date(2026, 10, 1)
            and (symbol, f"{year}-{month:02}") not in known]
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        work = [pool.submit(acquire, out, s, m) for s, m in jobs]
        rows = [r.result() for r in work]
    manifest = out / "data-manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != rows:
            raise ValueError("Supplement changed")
    else:
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    print(f"Supplement: {len(rows)} archives / {sum(x['days'] for x in rows)} UTC bars")


def calendar_check(root, out, plan, scores):
    tape = load_history(root / "market", plan)
    for symbol, extra in load_history(out, plan).items():
        if set(tape[symbol]) & set(extra):
            raise ValueError("Overlap in supplement")
        tape[symbol].update(extra)

    def run(a, b):
        return {arm: {cost: simulate(tape, plan, scores["model"], a, b, arm, cost)
                      for cost in COSTS} for arm in ARMS}

    known = {x["start"] for x in scores["windows"]}
    bounds = quarters()
    fresh = [{"start": str(a), "end": str(b), "regime": classify(tape, a, b), "cases": run(a, b)}
             for a, b in zip(bounds, bounds[1:]) if str(a) not in known]
    combined = sorted(scores["windows"] + fresh, key=lambda x: x["start"])
    if len(combined) != 27 or any(a["end"] != b["start"] for a, b in zip(combined, combined[1:])):
        raise ValueError("Quarterly gap or duplicate")

    def describe(windows):
        groups = {}
        for arm in ARMS:
            groups[arm] = {}
            for cost in COSTS:
                result = summarize(windows, plan, arm, cost)
                result.pop("passed")  # Diagnostic cohorts have no selection gate.
                runs = [w["cases"][arm][cost] for w in windows]
                for key in ("fills", "round_trips", "gross_usdt", "fees_usdt", "slippage_usdt"):
                    result[key] = sum(run[key] for run in runs)
                groups[arm][cost] = result
        return groups
    return {"calendar_sha256": LOCK, "holdout_sha256": SCORE_HASH,
            "supplement_sha256": sha((out / "data-manifest.json").read_bytes()),
            "supplementary_quarters": fresh, "supplementary_summary": describe(fresh),
            "all_quarters_summary": describe(combined),
            "continuous": {str(a): run(a, bounds[-1]) for a in (date(2020, 1, 1), bounds[0])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.root / "calendar"
    if sha((out / "calendar-lock.json").read_bytes()) != LOCK:
        raise ValueError("Unexpected calendar protocol")
    plan, scores = approved(args.root)
    if args.fetch:
        supplement(args.root, out, plan)
        return
    sys.addaudithook(no_network)
    result = calendar_check(args.root, out, plan, scores)
    with (args.output or out / "calendar-results.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps({k: v["rules"] for k, v in result.items() if k.endswith("_summary")}, indent=2))


if __name__ == "__main__":
    main()
