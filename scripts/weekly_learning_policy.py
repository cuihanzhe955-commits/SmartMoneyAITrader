"""Mature observations calibrate a single predeclared switch. No execution service."""
from datetime import date
from statistics import mean, pstdev

from scripts.research_weekly_spot import DAY
from scripts.weekly_budget_book import near
from scripts.weekly_learning_data import mature, schedule, WEEK
from scripts.weekly_learning_model import predict
from scripts.weekly_rank_books import run_arm, portfolio
from scripts.weekly_rank_model import choose, centered


def confidence(spreads, probability_gap):
    if len(spreads) != 16:
        raise ValueError("Need all sixteen votes")
    votes = sum(v > 0. for v in spreads)
    advantage, dispersion = mean(spreads), pstdev(spreads)
    return dict(votes=votes, edge=advantage, spread_sd=dispersion, probability_gap=probability_gap,
                passes=votes >= 12 and advantage > dispersion and probability_gap > 0.)


def select(symbols, active, forecasts):
    """Return weights for one self-financing sleeve and all its diagnostic shadows."""
    if set(active) != set(forecasts):
        raise ValueError("Partial forecast")
    summary = {s: [mean(c) for c in zip(*values, strict=True)] for s, values in forecasts.items()}
    contrasts = centered([row[2:4] for row in summary.values()])
    signals = dict(zip(summary, contrasts, strict=True))
    half = {s: 200. if s in active else 0. for s in symbols}
    risk, shift = choose(symbols, {s: row[1] for s, row in active.items()}, signals)
    check = None
    if shift:
        a, b = shift["add"], shift["reduce"]
        delta = [x[2]-y[2] for x, y in zip(forecasts[a], forecasts[b], strict=True)]
        check = confidence(delta, summary[a][4]-summary[b][4])
        near(check["edge"], shift["edge"])
    accepted = bool(check and check["passes"])
    return dict(targets=dict(half=half, neural=risk, confident=risk if accepted else half),
                shifts=dict(neural=shift, confident=shift if accepted else None),
                predictions=dict(ai=signals), heads=summary, confidence=check)


def predict_days(panel, model, decisions, available):
    """Batch known features only. Never pass future calibration labels to the network."""
    if not decisions or date.fromisoformat(model["latest_bar"]) > min(decisions)-9*DAY:
        raise ValueError("Training and forecast overlap")
    xs = [panel.features(d, available) for d in decisions]
    rows = [v[0] for day in xs for group in day for v in group.values()]
    estimates = iter(predict(model, rows).transpose(1, 0, 2).tolist() if rows else [])
    result = []
    for d, day in zip(decisions, xs, strict=True):
        calls = []
        for symbols, active in zip(panel.groups, day, strict=True):
            preds = {s: next(estimates) for s in active}
            calls.append(dict(decision=str(d), cutoff=str(d-2*DAY), **select(symbols, active, preds)))
        result.append(calls)
    if next(estimates, None) is not None:
        raise ValueError("Surplus predictions")
    return result


def support(books, weeks):
    summary = dict(active_weeks=weeks)
    if not all(t["valid"] for t in books.values()):
        return dict(**summary, allowed=False, reason="missing_execution")
    a, h = books["confident"], books["half"]
    deltas = []
    for x, y in zip(a["weeks"], h["weeks"], strict=True):
        if x["start"] != y["start"]:
            raise ValueError("Mismatched validation week")
        near(x["capital"], y["capital"])
        deltas.append(x["net"]-y["net"])
    if len(deltas) != 26:
        raise ValueError("Calibration requires 26 contiguous weeks")
    excess, stripped = sum(deltas), sum(deltas)-max(deltas)
    near(excess, a["net"]-h["net"])
    reason = ("low_coverage" if weeks < 5 else
              "weak_spread" if stripped <= 0. else
              "drawdown" if a["dd"] > min(h["dd"], 8.) else "supported")
    return dict(**summary, allowed=reason == "supported", reason=reason, excess=excess,
                ex_best=stripped, dd=a["dd"], half_dd=h["dd"])


def calibrate(panel, model, d):
    _, dates = schedule(d)
    if mature(dates[-1]) > min(d-9*DAY, panel.end):
        raise ValueError("Trailing calibration outcome not mature")
    forecasts = predict_days(panel, model, dates, d-9*DAY)
    changed = sum(any(row["shifts"]["confident"] for row in day) for day in forecasts)
    arms = {"confident": [], "half": []}
    for group, weekly in zip(panel.groups, zip(*forecasts, strict=True), strict=True):
        tape = {s: panel.tape[s] for s in group}
        for k in arms:
            book = run_arm(tape, dates[0]+DAY, weekly, k, (10, 15))
            arms[k].append(book)
    results = support({k: portfolio(v) for k, v in arms.items()}, changed)
    return dict(start=str(dates[0]), last_decision=str(dates[-1]),
                last_observation=str(mature(dates[-1])), **results)


def forecast(panel, pack, d):
    anchor = date.fromisoformat(pack["decision"])
    gate = pack["calibration"]
    if not (anchor <= d < anchor+WEEK) or date.fromisoformat(gate["last_observation"]) > anchor-9*DAY:
        raise ValueError("Version is out of its locked period")
    rows = predict_days(panel, pack["model"], [d], d-2*DAY)[0]
    for row in rows:
        shift = row["shifts"]["confident"] if gate["allowed"] else None
        row["shifts"]["ai"] = shift
        row["targets"]["ai"] = row["targets"]["confident" if gate["allowed"] else "half"]
        row["reason"] = ("no_feasible_pair" if row["confidence"] is None else
                         "disagreement" if not row["confidence"]["passes"] else
                         "rotate" if shift else gate["reason"])
    return rows
