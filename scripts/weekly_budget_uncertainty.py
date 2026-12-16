"""Post-score uncertainty of MSE deltas, diagnostic only. No trading or refitting."""
from collections import defaultdict
import json
import random
import sys

from scripts.weekly_budget_data import ROOT, json_bytes, record, sha
from scripts.research_weekly_spot import no_network


def intervals(book):
    signals = defaultdict(list)
    for r in book["stats"]["labels"]:
        signals[r["day"]].append(r)
    curves = []
    for week in book["weekly"]:
        labels = signals[week["decision"]]
        curves.append([len(labels), *[
            sum((r["risk"][j]-r["observed"][j])**2 - (r["basic"][j]-r["observed"][j])**2
                for r in labels) for j in (0,1)]])
    if sum(x[0] for x in curves)!=book["stats"]["n"]:
        raise ValueError("Incomplete forecast clock")
    rng = random.Random(20261212)
    vals = [[],[]]
    n = len(curves)
    for _ in range(2000):
        draw = []
        for i in range(0,n,4):
            k = rng.randrange(n)
            draw.extend(curves[(k+l)%n] for l in range(min(4,n-i)))
        counts,a,b = map(sum,zip(*draw))
        if counts:
            vals[0].append(a/counts)
            vals[1].append(b/counts)
    return [[len(d), sorted(d)[int(.025*len(d))],sorted(d)[int(.975*len(d))-1]]
            if d else [0,None,None] for d in vals]


def diagnose(book):
    ai = book["cases"]["stress"]["arms"]["ai"]
    return dict(n=book["stats"]["n"],groups=book["symbols"],intervals=intervals(book),
                active_best_removed=min((ai["net"]-w["net"] for w in ai["weeks"]
                                         if w["capital"]>0),default=None))


if __name__ == "__main__":
    sys.addaudithook(no_network)
    raw = (ROOT/"results.json").read_bytes()
    if sha(raw)!=json.loads((ROOT/"verification.json").read_bytes())["digest"]:
        raise ValueError("Run the ledger audit first")
    proof = [diagnose(g) for g in json.loads(raw)["groups"]]
    record(ROOT/"forecast-uncertainty.json",json_bytes(proof))
    print(proof)
