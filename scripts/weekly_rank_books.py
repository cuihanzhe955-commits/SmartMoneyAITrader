"""Paired development books. Equal funding and synchronized week deletions."""
from collections import Counter
from datetime import date
from math import expm1
from statistics import mean

from scripts.research_weekly_spot import DAY, classify, drawdown
from scripts.weekly_budget_book import START, NoFill, near, paired, replay
from scripts.weekly_budget_eval import legacy
from scripts.weekly_budget_risk import outcome
from scripts.weekly_rank_model import centered, decision


def portfolio(books):
    """Four equal initial sleeves, never rebalance money between sleeves."""
    if not books or not all(x["valid"] for x in books):
        return dict(valid=False)
    def align(field, keys, time):
        for rows in zip(*(b[field] for b in books),strict=True):
            if len({r[time] for r in rows})!=1:
                raise ValueError("Misaligned independent sleeve")
            yield {time:rows[0][time],**{k:mean(r[k] for r in rows) for k in keys}}
    weeks = list(align("weeks",("net","initial","capital","cost"),"start"))
    path = list(align("marks",("nav","high","low","marked"),"day"))
    dd = drawdown(((m["high"],m["low"]) for m in path),START)
    metrics = {k:mean(b[k] for b in books)
               for k in ("net","gross","fee","slippage","turnover","deployed_days","marked_days")}
    near(sum(w["net"] for w in weeks),metrics["net"])
    near(path[-1]["nav"],START+metrics["net"])
    return dict(**metrics,dd=dd,valid=True,marks=path,weeks=weeks,
                fills=sum(b["fills"] for b in books))


def run_arm(tape,start,weekly,arm,rates):
    kind,_,suffix = arm.partition("_")
    targets = [w["targets"][kind] for w in weekly] if kind!="hold" else [dict.fromkeys(tape,200.)]*len(weekly)
    mode = "hold" if kind=="hold" else (suffix if suffix in ("daily","net") else "weekly")
    try:
        return replay(tape,start,targets,rates,mode=mode,late=suffix=="lag")
    except NoFill as e:
        return dict(valid=False,reason=str(e))


def sleeves(tape,models,spec,phase):
    first,n = spec["schedule"]
    d0 = date.fromisoformat(first)+phase*DAY
    n -= int(phase!=0)
    groups = []
    for symbols in spec["groups"]:
        data = {s:tape[s] for s in symbols}
        weeks = []
        for i in range(n):
            d = d0+i*7*DAY
            weeks.append(decision(data,d,models[d.year]))
        groups.append(dict(symbols=symbols,weekly=weeks,n=n,start=str(d0),
                           active=dict(Counter(len(w["predictions"]["ai"]) for w in weeks))))
    return groups


def run_period(tape,groups,rates,arm_names,*,primary=False):
    books = []
    for g in groups:
        sub = {s:tape[s] for s in g["symbols"]}
        d = date.fromisoformat(g["start"])
        cohort = {k:run_arm(sub,d+DAY,g["weekly"],k,rates) for k in arm_names}
        if primary:
            cohort["cash"] = dict(net=0.,dd=0.,valid=True)
            cohort["legacy"] = legacy(sub,d,g["n"],rates)
        books.append(cohort)
    total = {k:portfolio([r[k] for r in books]) for k in arm_names}
    summary = {k:{field:value for field,value in r.items() if field not in ("marks","weeks")}
               for k,r in total.items()}
    result = dict(summary=summary,invalid=[[i,k,r["reason"]] for i,b in enumerate(books)
                                        for k,r in b.items() if not r["valid"]])
    # Sensitivity batches only carry ai_net, ai_lag, etc., never the primary pair.
    if all(total.get(k,{}).get("valid") for k in ("ai","half")):
        result["pair"] = paired(total["ai"],total["half"])
        result["by_group"] = [dict(ai=b["ai"]["net"],half=b["half"]["net"],
                                   excess=b["ai"]["net"]-b["half"]["net"]) for b in books]
    if primary:
        result["books"] = books
        result["total"] = {k:total[k] for k in ("ai","half")}
    return result


def labels(tape,groups):
    """Summarize centered errors on decision dates only after targets have been fixed."""
    by_day, rotations = {}, []
    for g in groups:
        for w in g["weekly"]:
            active = w["predictions"]["ai"]
            if len(active)<2:
                continue
            d = date.fromisoformat(w["decision"])
            values = [outcome(tape[s],d) for s in active]
            true = {s:[expm1(r),dip] for s,(r,dip) in zip(active,values,strict=True)}
            metrics = by_day.setdefault(w["decision"],[])
            for s,z in zip(active,centered(list(true.values())),strict=True):
                metrics.append([(active[s][j]-z[j])**2 for j in range(2)]+[v*v for v in z])
            if w["shifts"]["ai"]:
                move = w["shifts"]["ai"]
                x,y = true[move["add"]],true[move["reduce"]]
                rotations.append(dict(**move,decision=w["decision"],realized=x[0]-y[0],dip=x[1]-y[1]))
    mse = {}
    if by_day:
        for j,key in enumerate(("return","dip","flat_return","flat_dip")):
            mse[key] = mean(mean(x[j] for x in rows) for rows in by_day.values())
    return dict(weeks=len({r["decision"] for r in rotations}),rotations=rotations,mse=mse,
                comparable_dates=len(by_day),contrasts=sum(map(len,by_day.values())))


def concentration(groups,stress):
    names = sorted(s for g in groups for s in g["symbols"])
    net = dict.fromkeys(names,0.)
    deltas = []
    for g,b in zip(groups,stress["books"],strict=True):
        for w,a,h in zip(g["weekly"],b["ai"]["weeks"],b["half"]["weeks"],strict=True):
            m = w["shifts"]["ai"]
            inc = (a["net"]-h["net"])/len(groups)
            if not m:
                near(inc,0.)
                continue
            for s in ("add","reduce"):
                net[m[s]] += inc
            deltas.append(dict(decision=w["decision"],add=m["add"],reduce=m["reduce"],
                               change=inc,base=h["net"]/len(groups)))
    excess = stress["pair"]["excess"]
    near(sum(r["change"] for r in deltas),excess)
    return dict(weighted_changes=deltas,without_coin={k:excess-v for k,v in net.items()})


def split_regimes(tape,total):
    """Describe whole 13-week blocks after simulation. No regime data used for forecasts."""
    result = []
    for i in range(0,len(total["ai"]["weeks"]),13):
        chunk = total["ai"]["weeks"][i:i+13]
        t = date.fromisoformat(chunk[0]["start"])
        out = dict(start=str(t),weeks=len(chunk),regime=classify(tape,t,t+7*len(chunk)*DAY))
        for k in ("ai","half"):
            book = total[k]
            path = book["marks"][i*7:(i+len(chunk))*7]
            init = book["weeks"][i]["initial"]
            out[k] = dict(net=sum(w["net"] for w in book["weeks"][i:i+len(chunk)]),
                          dd=drawdown(((p["high"],p["low"]) for p in path),init))
        result.append(out)
    return result
