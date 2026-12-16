"""Self-funded, spot-only book for frozen weekly quote budgets."""
from datetime import date
import math
import random
import statistics as st

from scripts.research_weekly_spot import DAY, drawdown

START = 10_000.


class NoFill(ValueError):
    pass


def near(a,b):
    if not math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-12):
        raise ValueError(f"Unreconciled amounts: {a} / {b}")


def price(series,t,late):
    bar = series[t+DAY]
    return bar.close if late else bar.opening


def replay(tape, start, targets, rates, *, mode="weekly", late=False):
    """Start at UTC date 'start'. Each weekly sleeve exits before the next entry."""
    if mode not in ("weekly","daily","net","hold") or not targets:
        raise ValueError("Invalid schedule")
    fee,slip = (v/10000 for v in rates)
    cash, qty = START, dict.fromkeys(tape,0.)
    rows, marks, ledger = [], [], []
    gross = fees = friction = exposure = traded = 0.

    def value(t):
        return cash+sum(q*price(tape[s],t,late) for s,q in qty.items())

    def move(t,budget):
        nonlocal cash, fees, friction, traded
        diffs = {s:amt-qty[s]*price(tape[s],t,late) for s,amt in budget.items()}
        for s,diff in sorted(diffs.items(),key=lambda pair:pair[1]):
            if abs(diff)<1e-10:
                continue
            ref = price(tape[s],t,late)
            units = diff/ref
            impact = abs(diff)*slip
            signed = diff+impact
            commission = abs(signed)*fee
            volume = tape[s][t+DAY].quote
            if volume<1e6 or abs(signed)>.001*volume:
                raise NoFill(f"{s} {t} volume={volume:.2f} notional={abs(signed):.2f}")
            cash -= signed+commission
            qty[s] = budget[s]/ref
            if cash < 0 or qty[s]<0:
                raise ValueError("Would borrow")
            fees += commission
            friction += impact
            traded += abs(diff)
            ledger.append(dict(day=str(t),symbol=s,reference=ref,units=units,fee=commission,
                               slippage=impact,cash=cash,week=len(rows)))

    for i,weight in enumerate(targets):
        if set(weight)!=set(tape) or any(not math.isfinite(v) or v<0 for v in weight.values()):
            raise ValueError("Invalid quote budget")
        first = start+i*7*DAY
        initial, old_cost = value(first), fees+friction
        if mode!="hold" or i==0:
            move(first,weight)
        opening = value(first)-cash
        if mode!="hold" or i==0:
            near(opening,sum(weight.values()))
        path = []
        for j in range(7):
            t = first+j*DAY
            if j and mode=="daily":
                move(t,weight)
            nav = value(t)
            exposure += nav-cash
            if mode=="daily":
                near(nav-cash,sum(weight.values()))
            high = low = cash
            for s,q in qty.items():
                bar = tape[s][t+(1+int(late))*DAY]
                high += q*bar.high
                low += q*bar.low
            end = value(t+DAY)
            gross += end-nav
            mark = dict(day=str(t),high=max(high,nav,end),low=min(low,nav,end),
                        nav=end,marked=nav-cash)
            path.append(mark)
            marks.append(mark)
        until = first+7*DAY
        if mode=="weekly" or i==len(targets)-1:
            move(until,dict.fromkeys(tape,0.))
            path[-1]["nav"] = cash
            path[-1]["low"] = min(path[-1]["low"],cash)
        final = value(until)
        rows.append(dict(start=str(first),net=final-initial,cost=fees+friction-old_cost,
                         capital=opening,initial=initial))
        near(final-START,gross-fees-friction)
    if any(abs(q)>1e-10 for q in qty.values()):
        raise ValueError("Nonflat terminal book")
    near(sum(w["net"] for w in rows),cash-START)
    near(sum(w["cost"] for w in rows),fees+friction)
    return dict(valid=True,net=cash-START,gross=gross,fee=fees,slippage=friction,
                turnover=traded,fills=len(ledger),deployed_days=7*sum(w["capital"] for w in rows),
                marked_days=exposure,dd=drawdown(((m["high"],m["low"]) for m in marks),START),
                weeks=rows,marks=marks,ledger=ledger)


def without(book,omit):
    # Independent flat-to-flat weeks only. No rescaling of any remaining position.
    trace = []
    equity = START
    for i,w in enumerate(book["weeks"]):
        if i==omit:
            continue
        offset = equity-w["initial"]
        trace.extend((m["high"]+offset,m["low"]+offset) for m in book["marks"][7*i:7*i+7])
        equity += w["net"]
    return dict(net=equity-START,dd=drawdown(trace,START))


def ci(deltas):
    rng = random.Random(20261212)
    n = len(deltas)
    sims = []
    for _ in range(2000):
        sample = []
        for i in range(0,n,4):
            a = rng.randrange(n)
            sample.extend(deltas[(a+j)%n] for j in range(min(4,n-i)))
        sims.append(sum(sample)/n)
    sims.sort()
    return [sims[50],sims[1949]]


def paired(ai,half):
    for a,h in zip(ai["weeks"],half["weeks"],strict=True):
        if a["start"]!=h["start"]:
            raise ValueError("Calendar mismatch")
        near(a["capital"],h["capital"])
    diff = [a["net"]-h["net"] for a,h in zip(ai["weeks"],half["weeks"])]
    def deletion(key):
        k = max(range(len(diff)),key=key)
        x,y = without(ai,k),without(half,k)
        return dict(week=ai["weeks"][k]["start"],ai=x,half=y,excess=x["net"]-y["net"])
    return dict(excess=sum(diff),positive=sum(v>1e-8 for v in diff),
                negative=sum(v< -1e-8 for v in diff),median=st.median(diff),
                average=sum(diff)/len(diff),interval=ci(diff),
                top_ai=deletion(lambda i:ai["weeks"][i]["net"]),
                top_half=deletion(lambda i:half["weeks"][i]["net"]),
                top_excess=deletion(diff.__getitem__))
