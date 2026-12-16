"""Run the registered offline comparison; never touch the forward calendar."""
from collections import Counter
from datetime import date
import statistics as st
import sys

from scripts.research_weekly_spot import DAY, classify, load_plan, no_network, simulate
from scripts.weekly_blind_archive import OLD
from scripts.weekly_budget_data import ROOT, LOCK, plan, read, json_bytes, record, sha
from scripts.weekly_budget_risk import fit, predict, outcome, allocation
from scripts.weekly_budget_book import START, NoFill, paired, replay


def forecasts(tape, d0, n, model):
    weeks = []
    for i in range(n):
        d = d0+i*7*DAY
        signals = {s:predict(bars,d,model) for s,bars in tape.items()}
        targets = {k:allocation(signals,rank) for k,rank in (
            ("half",None),("ai","score"),("return_only","growth"))}
        weeks.append(dict(decision=str(d),cutoff=str(d-2*DAY),signals=signals,targets=targets))
    return weeks


def errors(tape,weeks):
    rows = []
    ranking = []
    for w in weeks:
        d = date.fromisoformat(w["decision"])
        changes = {}
        for s,x in w["signals"].items():
            if not x["eligible"]:
                continue
            label = outcome(tape[s],d)
            changes[w["targets"]["ai"][s]] = label
            rows.append(dict(symbol=s,day=str(d),observed=label,**x))
        if 300 in changes:
            ranking.append([changes[300][k]-changes[100][k] for k in (0,1)])
    stats = {}
    for i,key in enumerate(("growth","downside")):
        values = {}
        for k in ("prior","basic","risk",*(["trailing"] if i else [])):
            residuals = [(r[k] if k=="trailing" else r[k][i])-r["observed"][i] for r in rows]
            if residuals:
                values[k] = dict(mse=st.mean(v*v for v in residuals),absolute=st.mean(map(abs,residuals)))
        stats[key] = values
    return dict(n=len(rows),rank_weeks=len(ranking),scores=stats,
                rank_wins=sum(v[0]>0 for v in ranking),safer=sum(v[1]<0 for v in ranking),
                eligible=dict(Counter(sum(x["eligible"] for x in w["signals"].values()) for w in weeks)),
                labels=rows)


def legacy(tape, d0, n, costs):
    plan0 = dict(load_plan(OLD/"frozen-plan.json"),assets=list(tape),target_pct_per_asset=2,
                 fee_bps=costs[0],slip_bps={"matched":costs[1]})
    try:
        return dict(valid=True,**simulate(tape,plan0,None,d0,d0+(7*n+1)*DAY,"rules","matched"))
    except ValueError as exc:
        if str(exc)!="Unverified simulated fill size":
            raise
        return dict(valid=False,reason=str(exc))


def comparison(tape,first,weekly,rates):
    books = {}
    def run(name,targets,**opts):
        try:
            books[name]=replay(tape,first,targets,rates,**opts)
        except NoFill as e:
            books[name]=dict(valid=False,reason=str(e))
    for arm in ("half","ai","return_only"):
        target = [w["targets"][arm] for w in weekly]
        run(arm,target)
        if arm!="return_only":
            run(arm+"_daily",target,mode="daily")
            run(arm+"_net",target,mode="net")
            run(arm+"_lag",target,late=True)
    run("hold",[dict.fromkeys(tape,200.)]*len(weekly),mode="hold")
    books["cash"]=dict(valid=True,net=0.,dd=0.)
    books["legacy_half"]=legacy(tape,first-DAY,len(weekly),rates)
    pair = None
    if books["ai"]["valid"] and books["half"]["valid"]:
        pair = paired(books["ai"],books["half"])
    return dict(arms=books,pair=pair)


def windows(tape,first,weekly,rates):
    rows = []
    for j in range(0,len(weekly),13):
        chunk = weekly[j:j+13]
        t = first+7*j*DAY
        end = t+7*len(chunk)*DAY
        row = dict(start=str(t),end=str(end),n=len(chunk),regime=classify(tape,t,end))
        for arm in ("ai","half"):
            try:
                r = replay(tape,t,[w["targets"][arm] for w in chunk],rates)
                row[arm] = {k:r[k] for k in ("net","dd","fills","valid")}
            except NoFill as e:
                row[arm] = dict(valid=False,reason=str(e))
        rows.append(row)
    return rows


def check(stats,cases):
    result = dict(rank_count=stats["rank_weeks"]>=30)
    for k,m in stats["scores"].items():
        result[k] = bool(m) and m["risk"]["mse"]<min(m[a]["mse"] for a in ("basic","prior"))
    for c in ("base","stress"):
        b,p = cases[c]["arms"],cases[c]["pair"]
        a,h = b["ai"],b["half"]
        result[c] = bool(p and a["net"]>0 and p["excess"]>0 and a["dd"]<=min(8,h["dd"])
                         and p["top_ai"]["ai"]["net"]>0 and p["top_excess"]["excess"]>0
                         and p["interval"][0]>0)
    for mode in ("net","daily","lag"):
        arms = cases["stress"]["arms"]
        a,h = [arms[k+"_"+mode] for k in ("ai","half")]
        result[mode] = (a["valid"] and h["valid"] and a["net"]>h["net"]
                        and (mode=="lag" or a["net"]>0))
    return result


def evaluate(tape,spec,model,short=False):
    start,n = spec["short" if short else "validation"]
    d0 = date.fromisoformat(start)
    weekly = forecasts(tape,d0,n,model)
    cases = {name:comparison(tape,d0+DAY,weekly,rates) for name,rates in spec["costs"].items()}
    stats = errors(tape,weekly)
    gates = check(stats,cases)
    return dict(symbols=list(tape),start=start,n=n,descriptive_only=short,weekly=weekly,
                stats=stats,cases=cases,gates=gates,passed=not short and all(gates.values()),
                windows=windows(tape,d0+DAY,weekly,spec["costs"]["stress"]))


def run():
    spec,tape = plan(),read()
    stop = date.fromisoformat(spec["train"][1])
    train = {s:{k:r for k,r in b.items() if k<=stop} for s,b in tape.items() if s not in spec["latest"]}
    model = fit(train,spec)
    record(ROOT/"model.json",json_bytes(model))
    groups = [evaluate({s:tape[s] for s in group},spec,model,group==spec["latest"])
              for group in [*spec["groups"],spec["latest"]]]
    return dict(protocol=LOCK,model=sha(json_bytes(model)),manifest=sha((ROOT/"manifest.json").read_bytes()),
                groups=groups,passed=all(g["passed"] for g in groups if not g["descriptive_only"]),
                historical_only=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    results = run()
    data = json_bytes(results)
    record(ROOT/"results.json",data)
    print(sha(data))
    for g in results["groups"]:
        print(g["symbols"],g["gates"],g["stats"]["rank_weeks"])
        print({k:r.get("reason") for k,r in g["cases"]["stress"]["arms"].items() if not r["valid"]})
