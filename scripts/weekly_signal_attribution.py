"""Decompose the frozen local logistic model into exposure and timing. No pilot IO."""
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

from scripts.research_weekly_spot import (
    COSTS, DAY, drawdown, estimate, features, fingerprint, load_history, load_plan, no_network,
    sha, simulate, train,
)

ORIGINAL = Path("artifacts/dec12-weekly-spot")
DIR = Path("artifacts/dec12-weekly-attribution")
LOCK = "1e3cbcc0f12c3680bd07a93a043b84bcea69a8a4358042062fafa659831b58dc"


def inputs():
    lock = (DIR / "protocol.json").read_bytes()
    if sha(lock) != LOCK:
        raise ValueError("Protocol mismatch")
    for key, expected in json.loads(lock)["hashes"].items():
        if sha((ORIGINAL / key).read_bytes()) != expected:
            raise ValueError("Historical input changed: " + key)
    plan = load_plan(ORIGINAL / "frozen-plan.json")
    raw = json.loads((ORIGINAL / "results.json").read_bytes())
    tape = load_history(ORIGINAL / "market", plan)
    for symbol, data in load_history(ORIGINAL / "calendar", plan).items():
        if tape[symbol].keys() & data.keys():
            raise ValueError("Overlapping dates")
        tape[symbol].update(data)
    model = train(tape, plan)
    if fingerprint(model) != raw["model_sha256"] or model != raw["model"]:
        raise ValueError("Model drift")
    cal = json.loads((ORIGINAL / "calendar/calendar-results.json").read_bytes())
    horizon = json.loads((ORIGINAL / "calendar/horizon-results.json").read_bytes())
    cohorts = {
        "quarters": [(w["start"], w["end"], w["cases"]) for w in raw["windows"]],
        "continuous": [("2022-04-01", "2026-10-01", cal["continuous"]["2022-04-01"])],
        "short": [(s, str(date.fromisoformat(s) + 42*DAY), r) for s, r in horizon["windows"].items()],
    }
    return tape, plan, model, cohorts


def training_control(tape, plan, model):
    start, end = map(date.fromisoformat, plan["training_utc"])
    d = start + (85 + plan["lag_days"]) * DAY
    count, weights, labels = 0, [], []
    while d + 8*DAY < end:
        for s in plan["assets"]:
            count += 1
            bars = tape[s]
            x = features(bars, d - 2*DAY)
            if x[1] > 0 and x[2] > 0:
                weights.append(2. if estimate(model, x) < .5 else 4.)
                labels.append(int(bars[d+8*DAY].close / bars[d+DAY].close - 1 > .005))
        d += DAY
    if count != model["train_rows"] or not weights:
        raise ValueError("Unexpected training population")
    return dict(rows=count, eligible=len(weights), target_pct=statistics.mean(weights),
                prior=statistics.mean(labels))


def label_rows(tape, orders, end):
    for order in orders:
        start = date.fromisoformat(order["fill"])
        for s, signal in order["signals"].items():
            if signal["target"] == 0:
                continue
            vals = dict(symbol=s, start=str(start), target=signal["target"], p=signal["model_score"])
            until = start + 7*DAY
            if until <= end:
                gross = tape[s][until].close / tape[s][start].close - 1
                vals.update(gross=gross, y=int(gross > .005))
            yield vals


def score(rows, prior):
    labels = [v for v in rows if "y" in v]
    groups = {}
    for w in (.02, .04):
        sample = [v for v in labels if v["target"] == w]
        groups[str(w)] = {"n":len(sample), "positives":sum(v["y"] for v in sample),
                          "mean_gross_pct":100*statistics.mean(v["gross"] for v in sample) if sample else None}
    return dict(n=len(labels), incomplete=len(rows)-len(labels), groups=groups,
                brier=statistics.mean((v["p"]-v["y"])**2 for v in labels) if labels else None,
                constant=statistics.mean((prior-v["y"])**2 for v in labels) if labels else None)


def account(rows, capital, scale=1.):
    """For the descriptive control, scale the whole rule book and leave the rest as cash."""
    if not 0 <= scale <= 1:
        raise ValueError("Control cannot borrow to match exposure")
    balance = capital
    marks = []
    days = 0
    quote_days = weight_days = 0.
    nets = []
    for r in rows:
        cash = capital
        events = defaultdict(list)
        for l in r["ledger"]:
            events[l["day"]].append(l)
        multiplier = balance / capital
        for day in r["equity"]:
            for fill in events.pop(day["day"], []):
                cash -= fill["units"]*fill["price"] + fill["fee"]
                if not math.isclose(cash, fill["cash"], abs_tol=1e-7):
                    raise ValueError("Cash mismatch")
            nav = capital + scale*(day["nav"]-capital)
            deployed = (day["nav"]-cash)*scale
            if deployed < -1e-6 or deployed > nav + 1e-6:
                raise ValueError("Invalid gross exposure")
            quote_days += max(0., deployed)
            weight_days += max(0., deployed)/nav
            days += 1
            marks.append(tuple(multiplier*(capital+scale*(day[k]-capital)) for k in ("high","low")))
        if events or abs(cash - r["end_nav_usdt"]) > 1e-6:
            raise ValueError("Open inventory or orphaned event")
        nets.append(scale*r["net_usdt"])
        balance = multiplier*(capital+nets[-1])
    totals = {k:scale*sum(r[k] for r in rows) for k in ("gross_usdt","fees_usdt","slippage_usdt")}
    dd = drawdown(marks, capital)
    chain = 100*(balance/capital-1)
    return dict(**totals, net_usdt=sum(nets), quote_days=quote_days, mean_exposure_pct=100*weight_days/days,
                chained_pct=chain, chained_dd_pct=dd, return_on_dd=chain/dd if dd else None,
                positive=sum(x>0 for x in nets), traded=sum(bool(r["fills"]) for r in rows),
                net_by_window=nets, scale=scale, fills=sum(r["fills"] for r in rows))


def compare(rows, capital):
    summaries = {k:account(v,capital) for k,v in rows.items()}
    base, ml = summaries["rules"], summaries["local_ml"]
    if not base["quote_days"]:
        return dict(accounts=summaries, timing=None)
    scale = ml["quote_days"]/base["quote_days"]
    matched = account(rows["rules"], capital, scale)
    if not math.isclose(matched["quote_days"], ml["quote_days"], abs_tol=1e-6):
        raise ValueError("Quote-days not aligned")
    delta = [a-b for a,b in zip(ml["net_by_window"],matched["net_by_window"],strict=True)]
    return dict(accounts=summaries, descriptive_only=matched, timing=dict(
        net_delta_usdt=sum(delta), dd_reduction_pp=matched["chained_dd_pct"]-ml["chained_dd_pct"],
        ex_best_delta=sum(delta)-max(delta), better=sum(d>1e-7 for d in delta),
        worse=sum(d< -1e-7 for d in delta)))


def run():
    tape, plan, model, studies = inputs()
    control = training_control(tape, plan, model)
    report = dict(protocol=LOCK, model=fingerprint(model), training=control, cohorts={})
    for name, groups in studies.items():
        result, labels = {}, []
        for case in COSTS:
            rows = defaultdict(list)
            for start, end, saved in groups:
                a, b = map(date.fromisoformat, (start, end))
                for arm in ("rules", "local_ml"):
                    row = simulate(tape, plan, model, a, b, arm, case)
                    if row != saved[arm][case]:
                        raise ValueError(f"Baseline drift {name}/{start}/{arm}/{case}")
                    rows[arm].append(row)
                if case == "stress":
                    labels.extend(label_rows(tape, rows["local_ml"][-1]["decisions"], b))
                for label, pct in (("half", 2.), ("training_weight", control["target_pct"])):
                    fixed = dict(plan, target_pct_per_asset=pct)
                    rows[label].append(simulate(tape, fixed, model, a, b, "rules", case))
            result[case] = compare(rows, plan["initial_usdt"])
            result[case]["control_ledgers"] = {k:rows[k] for k in ("half","training_weight")}
        report["cohorts"][name] = dict(cases=result, scores=score(labels, control["prior"]),
                                       observations=labels, starts=[s for s,_,_ in groups])
    return report


if __name__ == "__main__":
    sys.addaudithook(no_network)
    data = run()
    blob = (json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n").encode()
    dest = DIR / "comparison.json"
    if dest.exists():
        if dest.read_bytes() != blob:
            raise ValueError("Different evidence on repeat")
    else:
        with dest.open("xb") as f:
            f.write(blob)
    print(sha(blob), data["training"])
