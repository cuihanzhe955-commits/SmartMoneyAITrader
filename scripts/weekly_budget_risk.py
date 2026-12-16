"""No execution dependencies. The fit, forecasts and matured targets are separate."""
from datetime import date
import math
import statistics as st

from scripts.research_weekly_spot import DAY
from scripts.weekly_blind_forest import signal_vector
from scripts.weekly_payoff_model import fit_ridge, standard


def adverse(bars, cutoff):
    start = bars[cutoff - 7*DAY].close
    return max(0., 1 - min(bars[cutoff-i*DAY].low for i in range(7))/start)


def inputs(bars, cutoff):
    x = signal_vector(bars,cutoff)
    b = [bars[cutoff-i*DAY] for i in range(29)]
    r = [math.log(a.close/c.close) for a,c in zip(b,b[1:])]
    illiq = [abs(v)*1e6/bar.quote for v,bar in zip(r,b)]
    def downside(n):
        return math.sqrt(sum(min(0.,v)**2 for v in r[:n])/n)
    dips = [adverse(bars,cutoff-7*i*DAY) for i in range(4)]
    x.extend([downside(7),downside(28),dips[0],max(dips),
              st.mean((bar.close-bar.low)/bar.close for bar in b[:7]),
              st.mean(illiq[:7])/st.mean(illiq)-1 if sum(illiq) else 0.])
    volume = [bar.quote for bar in b[:7]]
    return x, x[1]>0 and x[2]>0 and min(volume)>=2e6 and st.median(volume)>=5e6


def outcome(bars, decision):
    # Opening price of UTC date d is stored on the candle whose END key is d+1.
    entry = decision+DAY
    first = bars[entry+DAY].opening
    end = bars[entry+8*DAY].opening
    low = min(bars[entry+i*DAY].low for i in range(1,8))
    return math.log(end/first), max(0.,1-low/first)


def fit(tape, spec):
    start, stop = map(date.fromisoformat,spec["train"])
    if stop+7*DAY>date.fromisoformat(spec["validation"][0]):
        raise ValueError("No embargo")
    rows = []
    # D+8 open has to be strictly earlier than stop. Never read the D+8 high or low.
    for i in range(87,(stop-start).days-8):
        d = start+i*DAY
        for group in spec["groups"]:
            for s in group:
                bars = tape[s]
                x,eligible = inputs(bars,d-2*DAY)
                if eligible:
                    rows.append((x,*outcome(bars,d),d))
    if len(rows)<500:
        raise ValueError("Too few eligible training labels")
    # Reuse the two-column least-squares solver. First column is continuous here.
    # Second targets divided by two before the solver's +/-0.25 clamp, doubled on read.
    def solve(n):
        return fit_ridge([(x[:n],max(-.25,min(.25,r)),loss/2) for x,r,loss,_ in rows])
    return dict(n=len(rows),last_open=str(max(row[-1] for row in rows)+8*DAY),
                prior=[st.mean(row[i] for row in rows) for i in (1,2)],
                basic=solve(15),risk=solve(21))


def heads(model,x):
    scaled = [1.,*standard(x,model["mu"],model["sd"])]
    ret, half = [math.fsum(v*b[j] for v,b in zip(scaled,model["beta"],strict=True))
                 for j in (0,1)]
    if not (math.isfinite(ret) and math.isfinite(half)):
        raise ValueError("Nonfinite forecast")
    return ret, min(1.,max(0.,2*half))


def predict(bars, d, model):
    x, ok = inputs(bars,d-2*DAY)
    ret, loss = heads(model["risk"],x)
    return dict(eligible=ok,prior=model["prior"],basic=heads(model["basic"],x[:15]),
                risk=(ret,loss),trailing=x[17],score=ret-loss,growth=ret)


def allocation(signals,rank=None):
    weights = {s:200. if row["eligible"] else 0. for s,row in signals.items()}
    active = sorted(s for s,q in weights.items() if q)
    if rank and len(active)>=2:
        active.sort(key=lambda s:signals[s][rank])
        worst,best = active[0],active[-1]
        if signals[best][rank]>signals[worst][rank]:
            weights[best] += 100.
            weights[worst] -= 100.
    return weights
