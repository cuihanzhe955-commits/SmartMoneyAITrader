"""Frozen BTC date test and separate out-of-asset transfer. Archive access only."""
from collections import defaultdict
from datetime import date
import json
import math
import random
import statistics
import sys
from pathlib import Path

from scripts.weekly_blind_archive import DIR, LOCK, OLD, json_bytes, locked, read, record
from scripts.weekly_blind_forest import fit, predict, signal_vector
from scripts.research_weekly_spot import (
    DAY, audit_ledger, classify, drawdown, load_history, load_plan, no_network,
    order_days, sha, simulate, transact,
)

ARMS = ("cash", "buy_hold", "rules", "half", "legacy", "forest5", "enriched")
FORECASTS = ("legacy", "forest5", "enriched", "prior")


def metrics(records):
    out = dict(n=len(records), full=sum(r["enriched"] >= .5 for r in records),
               brier={}, accuracy={}, balanced={}, triggers={})
    if not records:
        return out
    for k in FORECASTS:
        if not all(0 <= r[k] <= 1 and r["y"] in (0,1) for r in records):
            raise ValueError("Invalid forecast")
        out["brier"][k] = statistics.mean((r[k]-r["y"])**2 for r in records)
        out["accuracy"][k] = statistics.mean((r[k]>=.5)==r["y"] for r in records)
        out["triggers"][k] = sum(r[k]>=.5 for r in records)
        groups = [[(r[k]>=.5)==label for r in records if r["y"]==label] for label in (0,1)]
        out["balanced"][k] = statistics.mean(map(statistics.mean,groups)) if all(groups) else None
    return out


def block_interval(records, grid=None):
    if not records:
        return None, None
    by_date = defaultdict(list)
    for r in records:
        by_date[r["day"]].append((r["enriched"]-r["y"])**2 - (r["legacy"]-r["y"])**2)
    if grid is None:
        left,right = map(date.fromisoformat, (min(by_date),max(by_date)))
        grid = [str(left+k*DAY) for k in range(0,(right-left).days+1,7)]
    if set(by_date)-set(grid) or len(set(grid)) != len(grid):
        raise ValueError("Dates outside weekly clock")
    pairs = [(sum(by_date[d]),len(by_date[d])) for d in grid]
    rng = random.Random(20261212)
    samples = []
    n = len(pairs)
    for _ in range(2000):
        delta = count = 0
        for i in range(0,n,4):
            start = rng.randrange(n)
            for j in range(min(4,n-i)):
                x,k = pairs[(start+j)%n]
                delta += x
                count += k
        if count:
            samples.append(delta/count)
    samples.sort()
    if len(samples)<1900:
        return None, None
    return samples[int(.025*len(samples))], samples[math.ceil(.975*len(samples))-1]


def forecast_gate(records, grid=None):
    m = metrics(records)
    if not (m["n"]>=30 and 0 < m["full"] < m["n"]):
        return False
    b = m["brier"]
    upper = block_interval(records, grid)[1]
    return b["enriched"] < min(b["legacy"],b["prior"]) and upper is not None and upper<0


def decisions(tape, plan, start, end, model):
    # Forward labels are created separately and never passed to the trading code.
    signals = {}
    for d in order_days(start, end, plan):
        cutoff = d - 2*DAY
        signals[d] = {}
        for s, bars in tape.items():
            x = signal_vector(bars, cutoff)
            signals[d][s] = dict(price=bars[cutoff].close, eligible=x[1]>0 and x[2]>0,
                                 probabilities=predict(model,x))
    return signals


def label(tape, signals, end):
    rows, clock = [], []
    for d, items in signals.items():
        if d + 8*DAY > end:
            continue
        clock.append(str(d))
        for s,v in items.items():
            if v["eligible"]:
                first = tape[s][d+DAY].close
                ret = tape[s][d+8*DAY].close/first-1
                rows.append(dict(day=str(d), symbol=s, y=int(ret>.005), gross=ret, **v["probabilities"]))
    return rows, clock


def conditional(tape, plan, first, end, forecasts, arm, scenario):
    cash = initial = plan["initial_usdt"]
    fee, slip = plan["fee_bps"]/1e4,plan["slip_bps"][scenario]/1e4
    held = dict.fromkeys(tape,0.)
    pending, orders, ledger, path = {}, [], [], []
    for i in range((end-first).days+1):
        d = first+i*DAY
        if i:
            high = cash+sum(q*tape[s][d].high for s,q in held.items())
            low = cash+sum(q*tape[s][d].low for s,q in held.items())
            if d == end:
                pending = {s:-q for s,q in held.items()}
            cash = transact(tape,cash,held,pending,d,fee,slip,ledger,plan)
            pending = {}
            nav = cash+sum(q*tape[s][d].close for s,q in held.items())
            path.append(dict(day=str(d), high=max(high,nav), low=min(low,nav), nav=nav))
        if d not in forecasts:
            continue
        info = forecasts[d]
        nav = cash+sum(q*info[s]["price"] for s,q in held.items())
        signals = {}
        for s,q in held.items():
            x = info[s]
            prob = x["probabilities"][arm]
            weight = (.04 if prob>=.5 else .02) if x["eligible"] else 0.
            change = weight*nav/x["price"]-q
            if q and weight and abs(change*x["price"]/nav) <= .01:
                change = 0.
            pending[s] = change
            signals[s] = dict(price_seen=x["price"], target=weight, quantity=change, model_score=prob)
        orders.append(dict(decision=str(d), as_of=str(d-2*DAY), fill=str(d+DAY), signals=signals))
    audit = audit_ledger(ledger,tape,initial,fee,slip)
    if abs(audit["end_nav_usdt"]-cash)>1e-7 or pending or any(abs(h)>1e-10 for h in held.values()):
        raise ValueError("Unsettled simulated portfolio")
    return dict(**audit, decisions=orders, ledger=ledger, equity=path,
                max_drawdown_pct=drawdown(((p["high"],p["low"]) for p in path), initial))


def run_arm(tape, plan, start, end, model, predictions, arm, case):
    try:
        if arm in ("legacy","forest5","enriched"):
            out = conditional(tape,plan,start,end,predictions,arm,case)
            if arm=="legacy":
                orig = simulate(tape,plan,model["legacy"],start,end,"local_ml",case)
                if out["ledger"]!=orig["ledger"] or out["equity"]!=orig["equity"]:
                    raise ValueError("Implementation drift vs original sizing")
        else:
            if arm=="half":
                plan = dict(plan, target_pct_per_asset=2)
            out = simulate(tape,plan,None,start,end,"rules" if arm=="half" else arm,case)
        return dict(valid=True,**out)
    except ValueError as e:
        if str(e)!="Unverified simulated fill size":
            raise
        return {"valid":False,"reason":str(e)}


def period(tape, plan, first, end, model, costs):
    signals = decisions(tape,plan,first,end,model)
    cases = {}
    for case,(fee,slip) in costs.items():
        cfg = dict(plan, assets=list(tape), fee_bps=fee, slip_bps={case:slip})
        cases[case] = {arm:run_arm(tape,cfg,first,end,model,signals,arm,case) for arm in ARMS}
    rows,clock = label(tape,signals,end)
    return dict(start=str(first),end=str(end),cases=cases,labels=rows,clock=clock,
                regime=classify(tape,first,end))


def quarter_stats(groups, case, arm):
    rows = [g["cases"][case][arm] for g in groups]
    missing = [g["start"] for g,r in zip(groups,rows) if not r["valid"]]
    if missing:
        return dict(valid=False,missing=missing)
    net = [r["net_usdt"] for r in rows]
    path, factor = [], 1.
    for r in rows:
        path.extend((p["high"]*factor,p["low"]*factor) for p in r["equity"])
        factor *= r["end_nav_usdt"]/10000
    return dict(valid=True, total=sum(net), positive=sum(x>0 for x in net),
                losses=[g["start"] for g,x in zip(groups,net) if x<0],
                median=statistics.median(net), ex_best=sum(net)-max(net),
                worst=max(r["max_drawdown_pct"] for r in rows), chain=drawdown(path,10000.))


def income_gate(continuous, stats, cost):
    rows = continuous["cases"][cost]
    candidate, q = rows["enriched"], stats[cost]["enriched"]
    if not q["valid"] or not all(rows[a]["valid"] for a in ("rules","half","legacy","enriched")):
        return False
    return (candidate["net_usdt"]>max(0., *(rows[a]["net_usdt"] for a in ("rules","half","legacy")))
            and candidate["max_drawdown_pct"]<=min(8.,rows["rules"]["max_drawdown_pct"]+1.)
            and min(q["total"], q["median"],q["ex_best"])>0 and max(q["worst"],q["chain"])<=8.)


def study(key, train_tape, tape, train_dates, spec, plan):
    start,end = map(date.fromisoformat,spec[key]["score"])
    train_first,train_end = map(date.fromisoformat, train_dates)
    if train_end+7*DAY>start:
        raise ValueError("No embargo")
    model = fit(train_tape,train_first,train_end)
    if key=="transfer" and model["legacy"] != json.loads((OLD/"results.json").read_bytes())["model"]:
        raise ValueError("Frozen comparator training mismatch")
    raw = json_bytes(model)
    record(DIR/(key+".model.json"),raw)
    missing = {s:[str(d) for i in range(-86,(end-start).days+1) if (d:=start+i*DAY) not in t]
               for s,t in tape.items()}
    if any(missing.values()):
        return dict(passed=False,missing=missing)
    costs = spec["costs_per_side_bps"]
    continuous = period(tape,plan,start,end,model,costs)
    groups, d = [], start
    while d<end:
        until = date(d.year + int(d.month==10),d.month%12+3 if d.month<10 else 1,1)
        if until>end:
            raise ValueError("Incomplete quarter")
        groups.append(period(tape,plan,d,until,model,costs))
        d = until
    stats = {c:{a:quarter_stats(groups,c,a) for a in ARMS} for c in costs}
    rows,clock = continuous["labels"],continuous["clock"]
    check = {c:income_gate(continuous,stats,c) for c in ("base","stress")}
    check["prediction"] = forecast_gate(rows,clock)
    return dict(model_hash=sha(raw), training_n=model["training_count"], last_label=model["last_label"],
                quote="USD" if key=="primary" else "USDT", continuous=continuous, quarters=groups,
                quarter_stats=stats, prediction=metrics(rows), brier_delta_95=block_interval(rows,clock),
                gates=check, passed=all(check.values()))


def run():
    spec = locked()
    training, early, transfer, holes = read()
    plan = load_plan(OLD/"frozen-plan.json")
    old = load_history(OLD/"market",plan)
    first = study("primary",training,early,spec["primary"]["training"],spec,plan)
    second = study("transfer",old,transfer,plan["training_utc"],spec,plan)
    files = [DIR/"transfer/data-manifest.json",*sorted(DIR.glob("btc-*.receipt.json"))]
    return dict(lock=LOCK, sources={f.name:sha(f.read_bytes()) for f in files},
                holes=holes, primary=first, transfer=second, historical_only=True,
                both_pass=first["passed"] and second["passed"])


if __name__ == "__main__":
    sys.addaudithook(no_network)
    data = run()
    raw = json_bytes(data)
    record(DIR/"results.json",raw)
    print(sha(raw),{s:data[s].get("gates","missing") for s in ("primary","transfer")})
