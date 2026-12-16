"""Pre-registered within-date spread model. All timestamps are UTC dates."""
from datetime import date
from math import expm1, fsum, isfinite, log, sqrt
import random
from statistics import mean

from scripts.research_weekly_spot import DAY
from scripts.weekly_budget_risk import inputs, outcome
from scripts.weekly_payoff_model import solve

N = 25


def describe(bars, cutoff):
    x, ok = inputs(bars, cutoff)
    b = [bars[cutoff-i*DAY] for i in range(29)]
    daily = [log(a.close/z.close) for a,z in zip(b,b[1:])]
    power = sqrt(fsum(v*v for v in daily[:7]))

    def ticket(q):
        return fsum(c.quote for c in q)/sum(c.trades for c in q)

    x.extend([log(b[0].close/b[14].close), log(b[7].close/b[28].close),
              log(ticket(b[:7])/ticket(b[7:28])),
              fsum(max(0,v) for v in daily[:7])/power if power else 0.])
    if len(x)!=N or not all(map(isfinite,x)):
        raise ValueError("Bad rank features")
    return ok,x,daily


def training_panel(tape, first, latest_label):
    """Within-date contrasts. Endpoint keys for open labels point to next midnight."""
    starts = {s:min(bars) for s,bars in tape.items()}
    rows = []
    for offset in range(87,(latest_label-first).days-8+1):
        d = first+offset*DAY
        day = []
        for s in sorted(tape):
            if d-86*DAY<starts[s]:
                continue
            ok,x,_ = describe(tape[s],d-2*DAY)
            if ok:
                gain,dip = outcome(tape[s],d)
                day.append((s,x,(expm1(gain),dip)))
        if len(day)>=2:
            rows.append((d,day))
    return rows


def centered(values):
    cols = list(zip(*values,strict=True))
    averages = [mean(v) for v in cols]
    return [[v-m for v,m in zip(row,averages,strict=True)] for row in values]


def estimate(panel,year,*,shuffle=False):
    last = date(year,1,1)-9*DAY
    rng = random.Random(20261212+year)
    points = []
    dates = set()
    for d,day in panel:
        if d+8*DAY>last:
            continue
        if len({s for s,_,_ in day})!=len(day) or len(day)<2 or d in dates:
            raise ValueError("Expected unique symbols on unique complete dates")
        dates.add(d)
        contrasts = centered([x for _,x,_ in day])
        responses = centered([y for _,_,y in day])
        if shuffle:
            rng.shuffle(responses)
        divisor = sqrt(len(day))
        for x,y in zip(contrasts,responses,strict=True):
            if len(x)!=N or len(y)!=2:
                raise ValueError("Wrong model input width")
            points.append([(v/divisor) for v in x+y])
    if len(dates)<52:
        raise ValueError("Insufficient development dates")
    cols = list(zip(*points,strict=True))
    scale = [(sqrt(fsum(x*x for x in col)/len(dates)) or 1.) for col in cols[:N]]
    z = [[v/sd for v in col] for col,sd in zip(cols[:N],scale,strict=True)] + cols[N:]
    matrix = [[fsum(v*w for v,w in zip(z[i],col,strict=True))/len(dates)+.25*(i==j)
               for j,col in enumerate(z)] for i in range(N)]
    return dict(year=year,shuffle=shuffle,n_dates=len(dates),n_rows=len(points),
                last_label=str(max(dates)+8*DAY),scale=scale,beta=solve(matrix))


def infer(xs,model):
    centered_x = centered(xs)
    return [[fsum(v/s*b[j] for v,s,b in zip(x,model["scale"],model["beta"],strict=True))
             for j in range(2)] for x in centered_x]


def forecast(tape,d,models):
    cutoff = d-2*DAY
    features = {s:describe(tape[s],cutoff) for s in sorted(tape)}
    active = [s for s,v in features.items() if v[0]]
    predictions = {}
    for name,model in models.items():
        if model["year"]!=d.year or date.fromisoformat(model["last_label"])>cutoff-7*DAY:
            raise ValueError("Training embargo failed")
        predictions[name] = dict(zip(active,infer([features[s][1] for s in active],model),strict=True))
    return predictions,{s:features[s][2] for s in active}


def variance(history,amounts):
    if not history:
        return 0.
    day = [fsum(amounts[s]*history[s][i] for s in sorted(history)) for i in range(28)]
    avg = mean(day)
    return fsum((v-avg)**2 for v in day)/27


def choose(symbols,history,signals,*,risk=True):
    """At most one pre-funded rotation. Reject trades increasing predicted adverse move or variance."""
    if set(history)!=set(signals) or not set(history)<=set(symbols):
        raise ValueError("Not the expected set of scores")
    if not all(len(pair)==2 and all(map(isfinite,pair)) for pair in signals.values()):
        raise ValueError("Incomplete or nonfinite model output")
    half = {s:200. if s in signals else 0. for s in symbols}
    reference = variance(history,half)
    best,shift = half,None
    for a in sorted(history):
        for b in sorted(history):
            edge = signals[a][0]-signals[b][0]
            extra = signals[a][1]-signals[b][1]
            if edge<=.005 or (shift and edge<=shift["edge"]) or (risk and extra>0):
                continue
            target = {**half,a:300.,b:100.}
            projected = variance(history,target)
            if risk and projected>reference:
                continue
            best = target
            shift = dict(add=a,reduce=b,edge=edge,risk_delta=extra,
                         original_var=reference,new_var=projected)
    return best,shift


def decision(tape,d,models):
    scores,history = forecast(tape,d,models)
    targets = {"half":{s:200. if s in history else 0. for s in tape}}
    shifts = {}
    for arm,key in (("ai","ai"),("raw","ai"),("shuffled","shuffled")):
        targets[arm],shifts[arm] = choose(tape,history,scores[key],risk=arm!="raw")
    return dict(decision=str(d),cutoff=str(d-2*DAY),year=d.year,targets=targets,
                shifts=shifts,predictions=scores)
