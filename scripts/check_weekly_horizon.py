"""Replay every complete 42-day segment as a diagnostic. These are not forward records."""
import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

from scripts.observe_weekly_spot import approved
from scripts.research_weekly_spot import ARMS, COSTS, DAY, load_history, no_network, sha, simulate

LOCK = "0203fcf55235aed41472884ebea1f0181439428301373717fdb33d3bdea32730"


def run(root):
    folder = root / "calendar"
    if sha((folder / "horizon-lock.json").read_bytes()) != LOCK:
        raise ValueError("Horizon diagnostic changed")
    plan, scores = approved(root)
    tape = load_history(root / "market", plan)
    for symbol, data in load_history(folder, plan).items():
        if set(tape[symbol]).intersection(data):
            raise ValueError("Supplement overlaps primary inputs")
        tape[symbol].update(data)
    first = date(2022, 4, 1)
    first += (-first.weekday() % 7) * DAY
    end = date(2026, 10, 1)
    length = plan["forward"]["days"] * DAY
    count = (end - first) // length

    def compare(start, stop):
        return {a: {c: simulate(tape, plan, scores["model"], start, stop, a, c) for c in COSTS}
                for a in ARMS}

    periods = {str(first + j * length): compare(first + j * length, first + (j + 1) * length)
               for j in range(count)}
    offsets = {str(first + j * DAY): compare(first + j * DAY, end) for j in range(7)}

    def summarize(arm):
        groups = list(periods.values())
        traded = [all(w[arm][c]["round_trips"] >= plan["forward"]["min_round_trips"] for c in COSTS)
                  for w in groups]
        positive = [all(w[arm][c]["net_usdt"] > 0 for c in COSTS) for w in groups]
        safe = [all(w[arm][c]["max_drawdown_pct"] <= plan["max_drawdown_pct"] for c in COSTS)
                for w in groups]
        net = [w[arm]["stress"]["net_usdt"] for w in groups]
        return {"n": count, "no_trade": sum(not w[arm]["stress"]["fills"] for w in groups),
                "too_few_round_trips": count - sum(traded), "positive_both_costs": sum(positive),
                "outside_risk": count - sum(safe),
                "meeting_all": sum(a and b and c for a, b, c in zip(traded, positive, safe)),
                "stress_median_usdt": statistics.median(net), "stress_total_usdt": sum(net),
                "stress_worst_usdt": min(net), "stress_best_usdt": max(net),
                "stress_without_best_usdt": sum(net) - max(net),
                "continuous_stress_net_usdt": [row[arm]["stress"]["net_usdt"] for row in offsets.values()],
                "continuous_stress_dd_pct": [row[arm]["stress"]["max_drawdown_pct"] for row in offsets.values()]}

    return {"diagnostic_only": True, "specification_sha256": LOCK,
            "supplement_sha256": sha((folder / "data-manifest.json").read_bytes()),
            "first": str(first), "last_close": str(first + count * length), "offset_end": str(end),
            "summary": {a: summarize(a) for a in ARMS}, "windows": periods, "offsets": offsets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    result = run(args.root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print(result["first"], result["last_close"])
    for arm, summary in result["summary"].items():
        print(arm, json.dumps(summary))


if __name__ == "__main__":
    main()
