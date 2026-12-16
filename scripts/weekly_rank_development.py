"""Development-only, guarded calendar evaluation of a directional spread model."""
from datetime import date
from statistics import mean
import sys

from scripts.research_weekly_spot import DAY, no_network
from scripts.weekly_blind_archive import record, json_bytes
from scripts.weekly_rank_panel import ROOT, LOCK, plan, read, sha
from scripts.weekly_rank_model import training_panel, estimate
from scripts.weekly_rank_books import concentration, labels, run_period, sleeves, split_regimes


def qualify(metrics,cases,variants,phase,contrib):
    result = {"observations":metrics["weeks"]>=35}
    for scenario in ("base","stress"):
        run = cases[scenario]
        p = run.get("pair")
        a,h = [run["summary"][k] for k in ("ai","half")]
        result[scenario] = bool(p and a["net"]>0 and p["excess"]>0 and
                                p["top_ai"]["ai"]["net"]>0 and p["top_excess"]["excess"]>0 and
                                a["dd"]<=min(h["dd"],8.))
    primary = cases["stress"]
    a,shuffled = [primary["summary"][k] for k in ("ai","shuffled")]
    result["placebo"] = (a["valid"] and shuffled["valid"] and a["net"]>shuffled["net"])
    result["breadth"] = sum(row["excess"]>0 for row in primary.get("by_group",[]))>=3
    result["no_coin_dependency"] = bool(contrib and min(contrib["without_coin"].values())>0)
    result["paired_interval"] = bool(primary.get("pair") and primary["pair"]["interval"][0]>0)
    trades = metrics["rotations"]
    result["economic_rank"] = bool(trades and mean(x["realized"] for x in trades)>0)
    result["realized_downside"] = bool(trades and mean(x["dip"] for x in trades)<=0)
    for k in ("return","dip"):
        values = metrics["mse"]
        result[k+"_error"] = bool(values and values[k]<values["flat_"+k])
    for variant in ("net","daily","lag"):
        a,h = [variants["summary"][k+"_"+variant] for k in ("ai","half")]
        result[variant] = (a["valid"] and h["valid"] and a["net"]>max(h["net"],0.))
    result["calendar"] = sum(p.get("pair",{}).get("excess",0)>0 for p in phase)>=4
    return result


def run():
    spec = plan()
    tape,manifest = read(spec)
    record(ROOT/"manifest.json",json_bytes(manifest))
    print("Verified archives",len(manifest),flush=True)
    years = range(2023,2027)
    panel = training_panel(tape,date(2021,1,1),date(max(years),1,1)-9*DAY)
    models = {y:{"ai":estimate(panel,y),"shuffled":estimate(panel,y,shuffle=True)} for y in years}
    print([(k,v["ai"]["n_dates"],v["ai"]["last_label"]) for k,v in models.items()],flush=True)
    record(ROOT/"models.json",json_bytes(models))
    groups = sleeves(tape,models,spec,0)
    costs = spec["costs"]
    cases = {key:run_period(tape,groups,rates,("ai","half","raw","shuffled","hold"),primary=True)
             for key,rates in costs.items()}
    variants = run_period(tape,groups,costs["stress"],
                          tuple(k+"_"+mode for mode in ("net","daily","lag") for k in ("ai","half")))
    phase = []
    for j in range(1,7):
        alt = sleeves(tape,models,spec,j)
        r = run_period(tape,alt,costs["stress"],("ai","half"))
        phase.append(dict(offset=j,**r))
        print("Alternate calendar",j,"complete",bool(r.get("pair")),flush=True)
    metrics = labels(tape,groups)
    stress = cases["stress"]
    contrib,regimes = None,[]
    if stress.get("pair"):
        contrib = concentration(groups,stress)
        regimes = split_regimes(tape,stress["total"])
    gates = qualify(metrics,cases,variants,phase,contrib)
    return dict(development_only=True,protocol=LOCK,manifest=sha(json_bytes(manifest)),
                models=sha(json_bytes(models)),groups=groups,cases=cases,variants=variants,phase=phase,
                metrics=metrics,contribution=contrib,regimes=regimes,
                screen=gates,eligible_for_blind=all(gates.values()))


if __name__=="__main__":
    sys.addaudithook(no_network)
    data = run()
    raw = json_bytes(data)
    record(ROOT/"results.json",raw)
    print(sha(raw),data["screen"],flush=True)
