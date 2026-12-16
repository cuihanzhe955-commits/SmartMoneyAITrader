"""Small deterministic weekly direction model; no access to live or paper accounts."""
import math
import random
import statistics
from collections import defaultdict
from datetime import date

from scripts.research_weekly_spot import DAY, estimate, features, sigmoid


def signal_vector(bars, cutoff):
    x = features(bars, cutoff)
    b = [bars[cutoff-i*DAY] for i in range(29)]
    r = [math.log(t.close/u.close) for t,u in zip(b,b[1:])]
    volume = [getattr(t,"turnover",t.quote) for t in b[:28]]
    spread = [(t.high-t.low)/t.close for t in b[:28]]

    def ratio(a, den, default=0.):
        return a/den if den else default

    def location(n):
        low = min(v.low for v in b[:n])
        return ratio(b[0].close-low, max(v.high for v in b[:n])-low, .5)

    x.extend([r[0], math.log(b[0].close/b[3].close),
              ratio(statistics.stdev(r[:7]), x[3], 1.),
              ratio(sum(v*v for v in r if v < 0), sum(v*v for v in r), .5),
              ratio(sum(r[:14]), sum(map(abs, r[:14]))),
              location(7), location(1), math.log(4*sum(volume[:7])/sum(volume)),
              sum(((v>0)-(v<0))*q for v,q in zip(r[:7],volume[:7]))/sum(volume[:7]),
              ratio(4*sum(spread[:7]), sum(spread), 1.)])
    if not all(map(math.isfinite,x)):
        raise ValueError("Non-finite feature")
    return x


def examples(tape, first, end):
    result = []
    for offset in range(87, (end-first).days-8):
        d = first + offset*DAY
        for symbol,bars in tape.items():
            if any(d+j*DAY not in bars for j in range(-86,9)):
                continue
            x = signal_vector(bars, d-2*DAY)
            label = int(bars[d+8*DAY].close / bars[d+DAY].close - 1 > .005)
            result.append((d,symbol,x,label))
    return result


def legacy(rows, end):
    # Same batch solver and feature order as the original. Train on valid rows only.
    samples = [(x[:5],y) for _,_,x,y in rows]
    columns = list(zip(*(x for x,_ in samples)))
    mu = list(map(statistics.mean, columns))
    sd = [statistics.pstdev(v) or 1 for v in columns]
    samples = [([1.] + [(f-m)/s for f,m,s in zip(x,mu,sd)],y) for x,y in samples]
    w = [0.]*6
    for _ in range(500):
        grad = [0.]*6
        for x,y in samples:
            e = sigmoid(sum(a*b for a,b in zip(w,x))) - y
            for j,val in enumerate(x):
                grad[j] += val*e
        w = [a-.10*(g/len(samples)+(.02*a if i else 0.)) for i,(a,g) in enumerate(zip(w,grad))]
    return dict(version="local-logistic-weekly-v1", train_rows=len(rows),
                label_end_exclusive=str(end), mean=mu, scale=sd, weights=w)


def forest(rows, width):
    rng = random.Random(20261212)
    weekdays = [defaultdict(list) for _ in range(7)]
    prior = statistics.mean(y for _,_,_,y in rows)
    for d,_,x,y in rows:
        weekdays[d.weekday()][d].append((x,y))

    def grow(sample, depth):
        n = len(sample)
        yes = sum(y for x,y in sample)
        best_gain, split = 0., None
        if depth < 3 and n >= 24 and 0 < yes < n:
            for j in rng.sample(range(width), 4):
                values = sorted(x[j] for x,y in sample)
                for p in (1,2,3):
                    v = values[(n-1)*p//4]
                    left = [item for item in sample if item[0][j] <= v]
                    k = len(left)
                    if min(k,n-k) < 12:
                        continue
                    a = sum(y for x,y in left)
                    # Proportional to the weighted Gini decrease (same parent).
                    gain = (a*n-yes*k)**2 / (k*(n-k))
                    if gain > best_gain:
                        split = (j,v,left)
                        best_gain = gain
        if not split:
            return (yes+16*prior)/(n+16)
        j, v, left = split
        right = [item for item in sample if item[0][j] > v]
        return [j, v, grow(left,depth+1), grow(right,depth+1)]

    trees = []
    for i in range(98):
        dates = weekdays[i % 7]
        keys = sorted(dates)
        if not keys:
            raise ValueError("No valid examples for this weekday")
        sample = [item for _ in keys for item in dates[rng.choice(keys)]]
        trees.append(grow(sample,0))
    return trees


def forecast(trees, x):
    votes = []
    for tree in trees:
        while isinstance(tree, list):
            j, v, left, right = tree
            tree = left if x[j] <= v else right
        votes.append(tree)
    return statistics.mean(votes)


def fit(tape, start, end):
    rows = examples(tape, start, end)
    if len(rows) < 500 or max(d for d,_,_,_ in rows)+8*DAY >= end:
        raise ValueError("Insufficient or temporally invalid training rows")
    eligible = [y for d,s,x,y in rows if x[1]>0 and x[2]>0]
    return dict(legacy=legacy(rows,end), forest5=forest(rows,5), enriched=forest(rows,15),
                training_count=len(rows), eligible_count=len(eligible), prior=statistics.mean(eligible),
                last_label=str(max(d for d,_,_,_ in rows)+8*DAY))


def predict(model, x):
    return dict(legacy=estimate(model["legacy"],x[:5]), forest5=forecast(model["forest5"],x),
                enriched=forecast(model["enriched"],x), prior=model["prior"])
