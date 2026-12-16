"""Fixed-horizon spot research with a causal weekly clock and local logistic comparator."""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from scripts.research_daily_paper import no_network
from scripts.research_meme_modes import read_rows

DAY = timedelta(days=1)
ARMS = ("cash", "buy_hold", "rules", "local_ml")
COSTS = ("base", "stress")
DATA = "https://data.binance.vision/data/spot"
PLAN_HASH = "bbfab97690ed695de73635256cec12a4a558f3a9c056fd5b79f7c232a52fec3a"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def load_plan(path):
    raw = path.read_bytes()
    if sha(raw) != PLAN_HASH:
        raise ValueError("Frozen protocol mismatch")
    return json.loads(raw)


@dataclass(frozen=True)
class Bar:
    high: float
    low: float
    close: float
    quote: float
    trades: int


def parse_bar(row):
    opened = int(row[0])
    units = 1_000_000 if opened >= 100_000_000_000_000 else 1000
    span = 86400 * units
    if opened % span or int(row[6]) + 1 != opened + span:
        raise ValueError("Daily bar is not a full UTC day")
    price, high, low, close = map(float, row[1:5])
    quote, trades = float(row[7]), int(row[8])
    if not (0 < low <= price <= high < math.inf and low <= close <= high
            and 0 < quote < math.inf and trades > 0):
        raise ValueError("Invalid spot candle or absent liquidity")
    ended = date(1970, 1, 1) + (opened // span + 1) * DAY
    return ended, Bar(high, low, close, quote, trades)


def verified_bars(path, symbol, period, checksum):
    name = f"{symbol}-1d-{period}.zip"
    if path.name != name or sha(path.read_bytes()) != checksum:
        raise ValueError(f"Wrong archive or digest: {name}")
    claim, label = path.with_suffix(".zip.CHECKSUM").read_text("ascii").split()
    if claim.lower() != checksum or label.lstrip("*") != name:
        raise ValueError(f"Wrong publisher checksum: {name}")
    bars = {}
    for row in read_rows(path):
        ended, bar = parse_bar(row)
        if ended in bars or not (ended - DAY).isoformat().startswith(period):
            raise ValueError(f"Duplicate or misplaced bar: {name}")
        bars[ended] = bar
    expected = calendar.monthrange(*map(int, period.split("-")))[1] if len(period) == 7 else 1
    if len(bars) != expected:
        raise ValueError(f"Missing daily observations: {name}")
    return bars


def load_history(root, plan):
    tape = {s: {} for s in plan["assets"]}
    source = root / "data-manifest.json"
    for item in json.loads(source.read_bytes()):
        symbol, month = item["symbol"], item["month"]
        path = (root / item["file"]).resolve()
        url = f"{DATA}/monthly/klines/{symbol}/1d/{path.name}"
        if not path.is_relative_to(root.resolve()) or item["url"] != url:
            raise ValueError("Invalid archive origin")
        rows = verified_bars(path, symbol, month, item["sha256"])
        if tape[symbol].keys() & rows.keys():
            raise ValueError("Overlapping daily files")
        tape[symbol].update(rows)
    return tape


def features(bars, cutoff):
    close = bars[cutoff].close
    history = [bars[cutoff - n * DAY].close for n in range(29)]
    daily = [math.log(a / b) for a, b in zip(history, history[1:])]
    returns = [math.log(close / bars[cutoff - d * DAY].close) for d in (7, 28, 84)]
    return [*returns, statistics.stdev(daily), close / max(history[:28]) - 1]


def sigmoid(v):
    return 1 / (1 + math.exp(-max(-35, min(35, v))))


def train(tape, plan):
    first, last = map(date.fromisoformat, plan["training_utc"])
    examples = []
    d = first + (85 + plan["lag_days"]) * DAY
    while d + 8 * DAY < last:
        for symbol in plan["assets"]:
            bars = tape[symbol]
            x = features(bars, d - plan["lag_days"] * DAY)
            y = int(bars[d + 8 * DAY].close / bars[d + DAY].close - 1 > .005)
            examples.append((x, y))
        d += DAY
    cols = list(zip(*(x for x, _ in examples)))
    means = list(map(statistics.mean, cols))
    scales = [statistics.pstdev(col) or 1 for col in cols]
    rows = [([1.0] + [(v - m) / sd for v, m, sd in zip(x, means, scales)], y) for x, y in examples]
    weights = [0.0] * 6
    for _ in range(500):
        gradient = [0.0] * 6
        for x, y in rows:
            delta = sigmoid(sum(a * b for a, b in zip(weights, x))) - y
            for i, value in enumerate(x):
                gradient[i] += value * delta
        weights = [w - .10 * (g / len(rows) + (.02 * w if i else 0.0))
                   for i, (w, g) in enumerate(zip(weights, gradient))]
    return {"version": "local-logistic-weekly-v1", "train_rows": len(rows),
            "label_end_exclusive": last.isoformat(), "mean": means, "scale": scales, "weights": weights}


def estimate(model, inputs):
    x = [(v - m) / sd for v, m, sd in zip(inputs, model["mean"], model["scale"])]
    return sigmoid(model["weights"][0] + sum(v * w for v, w in zip(x, model["weights"][1:])))


def make_order(tape, plan, model, arm, d, cash, positions):
    cutoff = d - plan["lag_days"] * DAY
    prices = {s: tape[s][cutoff].close for s in positions}
    nav = cash + sum(q * prices[s] for s, q in positions.items())
    signals = {}
    for s, qty in positions.items():
        x = features(tape[s], cutoff)
        probability = estimate(model, x) if arm == "local_ml" else None
        weight = plan["target_pct_per_asset"] / 100
        if arm == "cash" or (arm != "buy_hold" and not (x[1] > 0 and x[2] > 0)):
            weight = 0.0
        elif probability is not None and probability < .5:
            weight *= .5
        change = weight * nav / prices[s] - qty
        if qty and weight and abs(change * prices[s] / nav) <= plan["rebalance_band_pct"] / 100:
            change = 0.0
        signals[s] = {"target": weight, "quantity": change, "price_seen": prices[s],
                      "model_score": probability, "features": x}
    return {"decision": d.isoformat(), "as_of": cutoff.isoformat(), "fill": (d + DAY).isoformat(),
            "signals": signals}


def order_days(first, end, plan):
    d = first
    while d + DAY < end:
        yield d
        d += plan["decision_spacing_days"] * DAY


def transact(bars, cash, positions, orders, day, fee, slip, ledger, plan):
    for symbol, delta in sorted(orders.items(), key=lambda item: item[1]):
        if not delta:
            continue
        bar = bars[symbol][day]
        price = bar.close * (1 + math.copysign(slip, delta))
        value = delta * price
        commission = abs(value) * fee
        if bar.quote < plan["min_daily_quote_usdt"] or abs(value) / bar.quote * 100 > plan["max_participation_pct"]:
            raise ValueError("Unverified simulated fill size")
        cash -= value + commission
        positions[symbol] += delta
        if cash < -1e-7 or positions[symbol] < -1e-12:
            raise ValueError("Insufficient fully-paid spot inventory")
        ledger.append({"day": day.isoformat(), "symbol": symbol, "units": delta,
                       "price": price, "reference": bar.close, "fee": commission,
                       "slippage": abs(delta * (price - bar.close)), "cash": cash})
    return cash


def drawdown(path, initial):
    peak, worst = initial, 0.0
    for high, low in path:
        peak = max(peak, high)
        worst = max(worst, 100 * (1 - low / peak))
    return worst


def audit_ledger(ledger, tape, initial, fee, slip):
    inventory = {}
    cash, gross, fees, slippage, closed = initial, 0.0, 0.0, 0.0, 0
    for row in ledger:
        s, q = row["symbol"], row["units"]
        ref = tape[s][date.fromisoformat(row["day"])].close
        executed = ref * (1 + math.copysign(slip, q))
        cost = abs(q * executed) * fee
        movement = abs(q * ref) * slip
        cash -= q * executed + cost
        gross -= q * ref
        fees += cost
        slippage += movement
        inventory[s] = inventory.get(s, 0) + q
        if inventory[s] < -1e-10 or cash < -1e-7:
            raise ValueError("Unfunded spot replay")
        if q < 0 and abs(inventory[s]) < 1e-10:
            closed += 1
        for k, v in (("cash", cash), ("price", executed), ("reference", ref),
                     ("fee", cost), ("slippage", movement)):
            if not math.isclose(row[k], v, rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError(f"Ledger mismatch: {k}")
    if any(abs(q) > 1e-10 for q in inventory.values()) or not math.isclose(
            cash - initial, gross - fees - slippage, abs_tol=1e-7):
        raise ValueError("Open inventory or unreconciled cash")
    return {"gross_usdt": gross, "fees_usdt": fees, "slippage_usdt": slippage,
            "net_usdt": cash - initial, "end_nav_usdt": cash, "round_trips": closed,
            "fills": len(ledger), "funding_usdt": 0, "model_api_usdt": 0}


def simulate(tape, plan, model, first, end, arm, scenario, *, observed=None, until=None):
    stop = min(end, until) if until else end
    if not first <= stop <= end or arm not in ARMS:
        raise ValueError("Invalid replay bounds or mode")
    initial = cash = plan["initial_usdt"]
    positions = dict.fromkeys(plan["assets"], 0.0)
    fee, slip = plan["fee_bps"] / 10000, plan["slip_bps"][scenario] / 10000
    decisions, ledger, path, pending = [], [], [], {}
    due = set(order_days(first, end, plan))
    d = first
    while d <= stop:
        if d > first:
            def mark(field):
                return cash + sum(q * getattr(tape[s][d], field) for s, q in positions.items())
            high, low = mark("high"), mark("low")
            if d == end:
                pending = {s: -q for s, q in positions.items()}
            cash = transact(tape, cash, positions, pending, d, fee, slip, ledger, plan)
            pending = {}
            nav = mark("close")
            path.append({"day": d.isoformat(), "high": max(high, nav), "low": min(low, nav), "nav": nav})
        if d in due and arm != "cash" and (arm != "buy_hold" or d == first):
            order = make_order(tape, plan, model, arm, d, cash, positions)
            if observed is not None and order != observed[d.isoformat()]:
                raise ValueError("Archived decision differs from its pre-fill record")
            decisions.append(order)
            pending = {s: v["quantity"] for s, v in order["signals"].items()}
        d += DAY
    result = {"decisions": decisions, "ledger": ledger, "equity": path}
    if stop < end:
        return result
    audit = audit_ledger(ledger, tape, initial, fee, slip)
    if abs(cash - audit["end_nav_usdt"]) > 1e-7:
        raise ValueError("Ending balance mismatch")
    result.update(audit, max_drawdown_pct=drawdown(((r["high"], r["low"]) for r in path), initial),
                  close_drawdown_pct=drawdown(((r["nav"], r["nav"]) for r in path), initial))
    return result


def classify(tape, first, end):
    changes = [b[end].close / b[first].close - 1 for b in tape.values()]
    daily = [statistics.mean(math.log(b[first + i * DAY].close / b[first + (i - 1) * DAY].close)
                             for b in tape.values()) for i in range(1, (end - first).days + 1)]
    change = statistics.mean(changes)
    vol = statistics.stdev(daily)
    return {"trend": "up" if change > .1 else "down" if change < -.1 else "flat",
            "high_volatility": vol >= .03, "change": change, "volatility": vol}


def summarize(windows, plan, arm, scenario):
    rows = [w["cases"][arm][scenario] for w in windows]
    net = [r["net_usdt"] for r in rows]
    initial = balance = plan["initial_usdt"]
    path = []
    for row in rows:
        factor = balance / initial
        path.extend((day["high"] * factor, day["low"] * factor) for day in row["equity"])
        balance = row["end_nav_usdt"] * factor
    chain_dd = drawdown(path, initial)
    worst = max(r["max_drawdown_pct"] for r in rows)
    traded = sum(r["fills"] > 0 for r in rows)
    positive = sum(v > 0 for v in net)
    valid = (len(rows) == len(plan["validation_utc_exclusive_end"]) and sum(net) - max(net) > 0
             and statistics.median(net) > 0 and positive >= plan["positive_windows"]
             and traded >= plan["min_traded_windows"] and max(worst, chain_dd) <= plan["max_drawdown_pct"])
    return {"net_usdt": sum(net), "chained_return_pct": 100 * (balance / initial - 1),
            "median_usdt": statistics.median(net), "net_ex_best_usdt": sum(net) - max(net),
            "positive": positive, "traded": traded, "chained_dd_pct": chain_dd,
            "worst_window_dd_pct": worst, "passed": valid}


def historical(root):
    plan = load_plan(root / "frozen-plan.json")
    tape = load_history(root / "market", plan)
    model = train(tape, plan)
    windows = []
    for left, right in plan["validation_utc_exclusive_end"]:
        first, end = map(date.fromisoformat, (left, right))
        if first < date.fromisoformat(plan["training_utc"][1]) or (
                windows and left < windows[-1]["end"]):
            raise ValueError("Training or other scoring window overlaps validation")
        cases = {arm: {cost: simulate(tape, plan, model, first, end, arm, cost)
                       for cost in COSTS} for arm in ARMS}
        windows.append({"start": left, "end": right, "regime": classify(tape, first, end), "cases": cases})
    summary = {arm: {s: summarize(windows, plan, arm, s) for s in COSTS} for arm in ARMS}
    return {"protocol_sha256": PLAN_HASH, "source_sha256": sha(Path(__file__).read_bytes()),
            "manifest_sha256": sha((root / "market" / "data-manifest.json").read_bytes()),
            "model": model, "model_sha256": fingerprint(model), "windows": windows,
            "summary": summary, "eligible_for_forward": all(s["passed"] for s in summary["rules"].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    report = historical(args.root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
