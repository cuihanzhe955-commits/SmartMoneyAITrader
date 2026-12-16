"""Predeclared two-head payoff test. No training on validation dates."""
from datetime import date
import math
import statistics
import sys

from scripts.research_weekly_spot import DAY, classify, load_plan, no_network, sha
from scripts.weekly_blind_archive import OLD, json_bytes, record
from scripts.weekly_blind_eval import (
    block_interval, conditional, decisions, forecast_gate, income_gate, label, metrics, quarter_stats, run_arm,
)
from scripts.weekly_blind_forest import examples, fit
from scripts.weekly_payoff_data import ROOT, LOCK, protocol, read_flow
from scripts.weekly_payoff_model import fit_both, outputs

GENERIC = ("cash","buy_hold","rules","half","legacy")
EXTRA = ("prior_forest","p_only","without_flow","enriched")


def forecasts(tape, plan, start, end, controls, ridge):
    book = decisions(tape,plan,start,end,controls)
    for d,by_symbol in book.items():
        for s,row in by_symbol.items():
            p,r,basic = outputs(tape[s],d-2*DAY,ridge)
            values = row["probabilities"]
            row["growth"] = r
            row["basic_growth"] = basic
            # The existing conditional executor uses the 0.5 threshold. Route explicit
            # booleans for payoff arms and store the real predicted return on the ledger.
            values.update(prior_forest=values["enriched"],p_only=p,
                          without_flow=int(basic>math.log1p(.005)),
                          enriched=int(r>math.log1p(.005)))
    return book


def evaluate_period(tape, plan, start, end, model, costs):
    book = forecasts(tape,plan,start,end,model["controls"],model["ridge"])
    cases = {}
    for case,(fee,slip) in costs.items():
        cfg = dict(plan,assets=list(tape),fee_bps=fee,slip_bps={case:slip})
        arms = {a:run_arm(tape,cfg,start,end,model["controls"],book,a,case) for a in GENERIC}
        for a in EXTRA:
            try:
                r = conditional(tape,cfg,start,end,book,a,case)
            except ValueError as exc:
                if str(exc)!="Unverified simulated fill size":
                    raise
                arms[a] = {"valid":False,"reason":str(exc)}
                continue
            if a in ("without_flow","enriched"):
                field = "growth" if a=="enriched" else "basic_growth"
                for order in r["decisions"]:
                    info = book[date.fromisoformat(order["decision"])]
                    for s,signal in order["signals"].items():
                        signal["above_cost"] = bool(signal.pop("model_score"))
                        signal["predicted_log_growth"] = info[s][field]
            arms[a] = dict(valid=True,**r)
        cases[case] = arms
    rows, clock = label(tape,book,end)
    for r in rows:
        info = book[date.fromisoformat(r["day"])][r["symbol"]]
        r["payoff_full"] = bool(r["enriched"])
        r["enriched"] = r["p_only"]  # binary head for Brier only
        r["growth"] = info["growth"]
        r["realized"] = math.log1p(r["gross"])
    return dict(start=str(start), end=str(end), cases=cases, labels=rows, clock=clock,
                regime=classify(tape,start,end))


def evaluate(tape, model, spec, plan):
    start, end = map(date.fromisoformat,spec["test"])
    costs = spec["costs_per_side_bps"]
    continuous = evaluate_period(tape,plan,start,end,model,costs)
    d = start
    quarters = []
    while d < end:
        stop = date(d.year+1,1,1) if d.month==10 else date(d.year,d.month+3,1)
        quarters.append(evaluate_period(tape,plan,d,stop,model,costs))
        d = stop
    if len(quarters)!=15 or d!=end:
        raise ValueError("Validation range incomplete")
    summary = {c:{a:quarter_stats(quarters,c,a) for a in GENERIC+EXTRA} for c in costs}
    rows,clock = continuous["labels"],continuous["clock"]
    metric = metrics(rows)
    constant = model["ridge"]["log_prior"]
    metric["payoff_full"] = sum(r["payoff_full"] for r in rows)
    metric["log_mse"] = statistics.mean((r["growth"]-r["realized"])**2 for r in rows) if rows else None
    metric["constant_log_mse"] = statistics.mean((constant-r["realized"])**2 for r in rows) if rows else None
    gates = {c:income_gate(continuous,summary,c) for c in ("base","stress")}
    gates["binary"] = forecast_gate(rows,clock)
    gates["payoff"] = (0<metric["payoff_full"]<len(rows)
                       and metric["log_mse"]<metric["constant_log_mse"])
    gates["coverage"] = all(g["cases"][c][a]["valid"] for g in [continuous,*quarters]
                            for c in ("base","stress") for a in GENERIC+EXTRA)
    return dict(assets=list(tape),continuous=continuous,quarters=quarters,
                quarter_stats=summary,prediction=metric,brier_delta_95=block_interval(rows,clock),
                gates=gates,passed=all(gates.values()))


def run():
    spec = protocol()
    tape = read_flow()
    start, stop = map(date.fromisoformat,spec["train"])
    if stop+7*DAY>date.fromisoformat(spec["test"][0]):
        raise ValueError("Training gap violated")
    train = {s:{d:v for d,v in bars.items() if d<stop} for s,bars in tape.items()}
    rows = examples(train,start,stop)
    model = dict(controls=fit(train,start,stop),ridge=fit_both(train,rows))
    record(ROOT/"model.json",json_bytes(model))
    plan = load_plan(OLD/"frozen-plan.json")
    books = [evaluate({s:tape[s] for s in group},model,spec,plan) for group in spec["groups"]]
    return dict(locked=LOCK,model=sha(json_bytes(model)),training_rows=len(rows),
                input_digest=sha((ROOT/"manifest.json").read_bytes()),
                books=books,passed=all(x["passed"] for x in books),historical_only=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    data = run()
    raw = json_bytes(data)
    record(ROOT/"results.json",raw)
    print(sha(raw),[b["gates"] for b in data["books"]])
