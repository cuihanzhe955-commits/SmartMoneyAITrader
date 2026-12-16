"""Independent fills-to-cash audit, omission and relative-ranking diagnostics."""
from collections import defaultdict
from datetime import date
import json
import math
import statistics as st
import sys

from scripts.audit_staged_weekly import audit, same
from scripts.research_weekly_spot import DAY, no_network
from scripts.weekly_budget_data import LOCK, ROOT, json_bytes, plan, read, record, sha


def verify_book(tape,g,arm,r,cost):
    fee, slip = [v/10000 for v in cost]
    start = date.fromisoformat(g["start"])+DAY
    late = arm.endswith("_lag")
    basis = arm.split("_")[0] if arm!="return_only" else arm
    # Daily and weekly-net diagnostics carry inventory across the rebalance boundary.
    independent = arm in ("ai","half","return_only","ai_lag","half_lag")
    cash = peak = 10000.
    qty = dict.fromkeys(tape,0.)
    fills = defaultdict(list)
    for f in r["ledger"]:
        fills[f["week"],f["day"]].append(f)
    fees = loss = raw = dd = turnover = days = committed = 0.

    def apply(i,d):
        nonlocal cash,fees,loss,turnover,raw
        for f in fills.pop((i,str(d)),[]):
            s,u = f["symbol"],f["units"]
            bar = tape[s][d+DAY]
            px = bar.close if late else bar.opening
            same(f["reference"],px)
            exchanged = px*u*(1+math.copysign(slip,u))
            if bar.quote<1e6 or abs(exchanged)>bar.quote*.001:
                raise ValueError("Impossible liquidity")
            commission = abs(exchanged)*fee
            friction = abs(px*u-exchanged)
            cash -= exchanged+commission
            qty[s] += u
            if cash<0 or qty[s]<-1e-8:
                raise ValueError("Invalid inventory")
            raw -= px*u
            turnover += abs(px*u)
            fees += commission
            loss += friction
            same(cash,f["cash"])
            same(commission,f["fee"])
            same(friction,f["slippage"])

    def amount(s,d):
        bar = tape[s][d+DAY]
        return qty[s]*(bar.close if late else bar.opening)

    if len(r["marks"])!=g["n"]*7:
        raise ValueError("Incomplete daily path")
    for i,(w,recipe) in enumerate(zip(r["weeks"],g["weekly"],strict=True)):
        entry=start+7*i*DAY
        if str(entry)!=w["start"]:
            raise ValueError("Entry day mismatch")
        before = cash+sum(amount(s,entry) for s in qty)
        same(before,w["initial"])
        paid = fees+loss
        for j in range(7):
            d=entry+j*DAY
            apply(i,d)
            notionals = {s:amount(s,d) for s in qty}
            invested = sum(notionals.values())
            if j==0:
                same(invested,w["capital"])
                committed += 7*invested
            if arm=="hold":
                if i==j==0:
                    for v in notionals.values():
                        same(v,200.)
            elif j==0 or arm.endswith("_daily"):
                for s,v in notionals.items():
                    same(v,recipe["targets"][basis][s])
            days += invested
            hi = cash+sum(q*tape[s][d+(1+late)*DAY].high for s,q in qty.items())
            lo = cash+sum(q*tape[s][d+(1+late)*DAY].low for s,q in qty.items())
            final = cash+sum(amount(s,d+DAY) for s in qty)
            hi,lo = max(hi,cash+invested,final),min(lo,cash+invested,final)
            if j==6:
                apply(i,d+DAY)
                if independent or i==g["n"]-1:
                    for q in qty.values():
                        same(q,0.)
                    lo,final=min(lo,cash),cash
            peak = max(peak,hi)
            dd=max(dd,(peak-lo)/peak*100)
            m=r["marks"][7*i+j]
            for field,v in (("high",hi),("low",lo),("nav",final),("marked",invested)):
                same(m[field],v)
        same(w["net"],final-before)
        same(w["cost"],fees+loss-paid)
    if fills:
        raise ValueError("Unexplained fills")
    for key,v in dict(net=cash-10000,fee=fees,slippage=loss,dd=dd,gross=raw,turnover=turnover,
                      marked_days=days,deployed_days=committed,fills=len(r["ledger"])).items():
        same(r[key],v)
    return r["fills"]


def explain(g):
    case = g["cases"]["stress"]
    a,h = [case["arms"][k] for k in ("ai","half")]
    labels = {(r["day"],r["symbol"]):r for r in g["stats"]["labels"]}
    shifts = []
    for w,ai,half in zip(g["weekly"],a["weeks"],h["weeks"],strict=True):
        weights = w["targets"]["ai"]
        if 300 not in weights.values():
            same(ai["net"],half["net"])
            continue
        full,small = [next(s for s,v in weights.items() if v==q) for q in (300,100)]
        x,y = [labels[w["decision"],s] for s in (full,small)]
        gross = 100*(math.exp(x["observed"][0])-math.exp(y["observed"][0]))
        delta = ai["net"]-half["net"]
        same(delta,gross-ai["cost"]+half["cost"])
        shifts.append(dict(start=ai["start"],over=full,under=small,delta=delta,half=half["net"],
                           gross=gross,actual_dip=100*(x["observed"][1]-y["observed"][1]),
                           pred_dip=100*(x["risk"][1]-y["risk"][1]),
                           pred_growth=100*(x["risk"][0]-y["risk"][0])))
    same(sum(x["delta"] for x in shifts),a["net"]-h["net"])
    # Recheck every single omitted week from the flat-to-flat net flows.
    same(min(a["net"]-x["net"] for x in a["weeks"]),case["pair"]["top_ai"]["ai"]["net"])
    same(min(a["net"]-x["net"]-h["net"]+y["net"] for x,y in zip(a["weeks"],h["weeks"])),
         case["pair"]["top_excess"]["excess"])
    def mean(k):
        return st.mean(x[k] for x in shifts) if shifts else None
    regime = {}
    for k in ("up","flat","down","high"):
        periods = [w for w in g["windows"] if w["regime"]["trend"]==k or
                   (k=="high" and w["regime"]["high_volatility"])]
        regime[k] = [len(periods),*[sum(w[arm]["net"] for w in periods) for arm in ("ai","half")]]
    return dict(weeks=shifts,regime=regime,means={k:mean(k) for k in ("gross","actual_dip","pred_growth","pred_dip")},
                half_nonpositive=sum(x["delta"] for x in shifts if x["half"]<=0),
                half_positive=sum(x["delta"] for x in shifts if x["half"]>0))


def verify():
    spec,tape = plan(),read()
    raw = (ROOT/"results.json").read_bytes()
    res = json.loads(raw)
    if (res["protocol"]!=LOCK or res["model"]!=sha((ROOT/"model.json").read_bytes())
            or res["manifest"]!=sha((ROOT/"manifest.json").read_bytes())):
        raise ValueError("Input changed")
    reports = []
    for g,group in zip(res["groups"],[*spec["groups"],spec["latest"]],strict=True):
        if g["symbols"]!=group:
            raise ValueError("Wrong sample")
        partial = {s:tape[s] for s in group}
        n = fills = 0
        invalid = []
        start = date.fromisoformat(g["start"])
        for case,rates in spec["costs"].items():
            for k,b in g["cases"][case]["arms"].items():
                if not b["valid"]:
                    invalid.append([case,k,b["reason"]])
                    continue
                if k=="legacy_half":
                    fills += audit(b,partial,start,start+(7*g["n"]+1)*DAY,rates)
                elif k=="cash":
                    same(b["net"],0.)
                else:
                    fills += verify_book(partial,g,k,b,rates)
                n += 1
        reports.append(dict(symbols=group,valid=n,fills=fills,rejections=invalid,diagnosis=explain(g)))
    return dict(digest=sha(raw),groups=reports)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    data = verify()
    record(ROOT/"verification.json",json_bytes(data))
    for g in data["groups"]:
        x=g["diagnosis"]
        print(g["symbols"],g["valid"],g["fills"],len(g["rejections"]))
        print(x["means"],x["half_nonpositive"],x["half_positive"])
        print(x["regime"])
