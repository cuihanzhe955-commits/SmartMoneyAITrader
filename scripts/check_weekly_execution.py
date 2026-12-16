"""Local-only sensitivity check on frozen orders. Never reselect a signal or infer fills."""
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import date

from scripts.research_weekly_spot import DAY, drawdown, load_history, load_plan, no_network, sha
from scripts.weekly_execution_data import DIR, LOCK, sources, archive

MODES = ("minute", "five", "extreme")


def price_row(order, bars, mode, residual):
    if mode not in MODES or len(bars) != 5:
        raise ValueError("Unknown or incomplete execution interval")
    selected = bars[:1] if mode == "minute" else bars
    q, close = order["units"], order["reference"]
    quote = sum(x["quote"] for x in selected)
    vwap = quote / sum(x["base"] for x in selected)
    if mode == "extreme":
        reference = max(x["high"] for x in selected) if q > 0 else min(x["low"] for x in selected)
        slip = 0.  # empirical extreme; no additional residual
    else:
        reference, slip = vwap, residual
    px = reference * (1 + math.copysign(slip, q))
    cost = abs(px*q)*.001
    participation = abs(px*q) / quote
    move_bps = (reference / close - 1) * math.copysign(10000., q)
    return dict(day=order["day"], symbol=order["symbol"], units=q, close=close,
                market_quote=quote, vwap=vwap, benchmark=reference, price=px, fee=cost,
                drift_bps=move_bps, drift_cost=q*(reference-close), residual_cost=q*(px-reference),
                ratio=participation, too_large=participation > .001)


def sensitivity(original, tape, market, mode, cost):
    residual = {"base": .0005, "stress": .0015}[cost]
    rows = [price_row(o, market[o["symbol"], o["day"]]["minutes"], mode, residual)
            for o in original["ledger"]]
    gross = -math.fsum(o["close"] * o["units"] for o in rows)
    drift = math.fsum(o["drift_cost"] for o in rows)
    paid = math.fsum(o["fee"] for o in rows)
    slip = math.fsum(o["residual_cost"] for o in rows)
    cash, positions = 10000., dict.fromkeys(tape, 0.)
    by_day = defaultdict(list)
    for row in rows:
        by_day[row["day"]].append(row)
    marks = []
    for day in original["equity"]:
        d = date.fromisoformat(day["day"])
        # Before the fill the old holdings span the preceding day. Include the
        # adjacent minutes for positions changing; no new prices used for orders.
        def mark(field):
            return cash + sum(q * getattr(tape[s][d], field) for s, q in positions.items())
        high, low, close = mark("high"), mark("low"), mark("close")
        changes = by_day.pop(str(d), [])
        # Daily extrema already cover the minute interval on the following day
        # for the new inventory. Cover additional units being sold during it here.
        hi_extra = lo_extra = 0.
        for row in changes:
            s, qty = row["symbol"], row["units"]
            if not math.isclose(row["close"], tape[s][d].close, rel_tol=1e-12):
                raise ValueError("Daily reference mismatch")
            if qty < 0:
                bars = market[s, str(d)]["minutes"][:1 if mode == "minute" else 5]
                hi_extra += -qty * (max(b["high"] for b in bars) - row["close"])
                lo_extra += -qty * (min(b["low"] for b in bars) - row["close"])
            positions[s] += qty
            cash -= qty * row["price"] + row["fee"]
            if min(positions.values()) < -1e-10 or cash < 0:
                raise ValueError("Unfunded execution proxy")
            row["illustrative_cash"] = cash
        marks.append((max(high, close + hi_extra, mark("close")),
                      min(low, close + lo_extra, mark("close"))))
    net = gross - drift - paid - slip
    if (by_day or any(abs(q) > 1e-10 for q in positions.values())
            or abs(cash-10000-net) > 1e-6 or abs(gross-original["gross_usdt"]) > 1e-6):
        raise ValueError("Failed inventory or cash check")
    return dict(price_only_net=net, gross_close=gross, drift=drift, fees=paid, residual=slip,
                original_net=original["net_usdt"], daily_dd_proxy_pct=drawdown(marks, 10000.),
                capacity_failures=sum(x["too_large"] for x in rows), orders=rows)


def summary(records, cost):
    fills = [o for r in records for o in r["orders"]]
    net = [r["price_only_net"] for r in records]
    moves = sorted(o["drift_bps"] for o in fills)
    positives = sum(x > 0 for x in net)
    oversize = sum(r["capacity_failures"] for r in records)
    total, med = sum(net), statistics.median(net)
    metrics = {k:sum(r[k] for r in records) for k in ("original_net", "gross_close", "drift", "fees", "residual")}
    return dict(**metrics, n=len(fills), capacity_failures=oversize,
                max_ratio=max((o["ratio"] for o in fills), default=0),
                adverse_over_budget=sum(m > {"base":5, "stress":15}[cost] for m in moves),
                median_move_bps=statistics.median(moves) if moves else None,
                p95_move_bps=moves[math.ceil(.95*len(moves))-1] if moves else None,
                positive=positives, price_only_net=total, ex_best=total-max(net), median=med,
                conditional_net_if_capacity_ok=total if not oversize else None,
                worst_daily_dd_proxy=max(r["daily_dd_proxy_pct"] for r in records),
                diagnostic_ok=(len(records) == 10 and not oversize and total > 0 and med > 0
                               and positives >= 5 and total > max(net)))


def run():
    quarters, keys = sources()
    market = {k:archive(k) for k in keys}
    root = DIR.parent / "dec12-weekly-spot"
    tape = load_history(root / "market", load_plan(root / "frozen-plan.json"))
    results, metrics = {}, {}
    for arm in ("cash", "rules", "local_ml", "buy_hold"):
        for cost in ("base", "stress"):
            for mode in MODES:
                label = f"{arm}/{cost}/{mode}"
                rows = {q["start"]:sensitivity(q["cases"][arm][cost], tape, market, mode, cost)
                        for q in quarters}
                results[label] = rows
                metrics[label] = summary(list(rows.values()), cost)
    return dict(lock=LOCK, market=list(market.values()), results=results, metrics=metrics,
                execution_diagnostic=metrics["rules/stress/five"]["diagnostic_ok"])


if __name__ == "__main__":
    sys.addaudithook(no_network)
    data = run()
    blob = (json.dumps(data, allow_nan=False, separators=(",",":")) + "\n").encode()
    path = DIR / "measurement.json"
    if path.exists():
        if blob != path.read_bytes():
            raise ValueError("Reproduction differs from the recorded result")
    else:
        with path.open("xb") as fp:
            fp.write(blob)
    print(sha(blob), data["metrics"]["rules/stress/five"])
