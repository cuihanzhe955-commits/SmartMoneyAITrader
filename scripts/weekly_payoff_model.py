"""Causal two-output weekly regression, with a training-only standardization."""
import math
import statistics

from scripts.research_weekly_spot import DAY
from scripts.weekly_blind_forest import signal_vector


def flow_features(bars, cutoff):
    block = [bars[cutoff-i*DAY] for i in range(28)]
    def imbalance(n):
        return 2 * sum(b.buyer_quote for b in block[:n])/sum(b.quote for b in block[:n])-1
    return [imbalance(7), imbalance(28),
            math.log(4*sum(b.trades for b in block[:7])/sum(b.trades for b in block))]


def standard(values, mu, sd):
    return [max(-4., min(4., (v-m)/s)) for v,m,s in zip(values,mu,sd,strict=True)]


def solve(matrix):
    """Solve a positive definite linear system with two right-hand sides."""
    n = len(matrix)
    a = [list(row) for row in matrix]
    for j in range(n):
        pivot = max(range(j,n), key=lambda i:abs(a[i][j]))
        a[j],a[pivot] = a[pivot],a[j]
        div = a[j][j]
        if abs(div)<1e-12:
            raise ValueError("Singular system")
        a[j] = [x/div for x in a[j]]
        for i in range(n):
            if i!=j:
                k = a[i][j]
                a[i] = [x-k*y for x,y in zip(a[i],a[j])]
    return [r[n:] for r in a]


def fit_ridge(samples):
    # Each sample is (features, positive label, weekly log return).
    cols = list(zip(*(r[0] for r in samples), strict=True))
    mu = [statistics.mean(c) for c in cols]
    sd = [statistics.pstdev(c) or 1. for c in cols]
    prepared = [[1.,*standard(x,mu,sd), y, max(-.25,min(.25,ret))] for x,y,ret in samples]
    z = list(zip(*prepared))
    n = len(cols) + 1
    matrix = [[math.fsum(a*b for a,b in zip(z[i],col))/len(samples)
               + (.25 if i==j and i>0 else 0.) for j,col in enumerate(z)] for i in range(n)]
    beta = solve(matrix)
    return dict(mu=mu,sd=sd,beta=beta)


def infer(fitted, x):
    features = [1.,*standard(x,fitted["mu"],fitted["sd"])]
    p,ret = [math.fsum(f*b[j] for f,b in zip(features,fitted["beta"],strict=True)) for j in range(2)]
    if not math.isfinite(p) or not math.isfinite(ret):
        raise ValueError("Nonfinite prediction")
    return max(0.,min(1.,p)),ret


def samples(tape, rows):
    enriched = []
    for d,s,x,y in rows:
        bars = tape[s]
        ret = math.log(bars[d+8*DAY].close/bars[d+DAY].close)
        enriched.append((x+flow_features(bars,d-2*DAY),y,ret))
    return enriched


def fit_both(tape, rows):
    data = samples(tape,rows)
    return dict(flow=fit_ridge(data),
                no_flow=fit_ridge([(x[:15],y,r) for x,y,r in data]),
                log_prior=statistics.mean(ret for x,y,ret in data if x[1]>0 and x[2]>0))


def outputs(bars, cutoff, fitted):
    x = signal_vector(bars,cutoff)
    prob, growth = infer(fitted["flow"], x+flow_features(bars,cutoff))
    _, basic = infer(fitted["no_flow"], x)
    return prob,growth,basic
