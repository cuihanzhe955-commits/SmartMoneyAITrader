"""A locked sizing experiment on archival prices. Never imports or runs the pilot."""
import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from scripts.fetch_staged_candles import LOCK, ROOT, SYMBOLS, digest, frozen, requests
from scripts.research_weekly_spot import (
    DAY, audit_ledger, drawdown, features, load_history, load_plan, no_network,
    order_days, simulate, transact,
)
from scripts.weekly_loss_breakdown import attribute

OLD = Path("artifacts/dec12-weekly-spot")
ARMS = ("rules", "stage_vol", "fixed4_vol", "full_vol", "buy_hold", "cash")
PAIR = ARMS[:2]


@dataclass(frozen=True)
class Daily:
    high: float
    low: float
    close: float
    quote: float  # Lower bound in USD. No trade count or exact quote volume supplied.


def parse_candles(rows, start, end):
    bars = {}
    for row in rows:
        if (not isinstance(row, list) or len(row) != 6
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
            raise ValueError("Invalid candle schema")
        ts, low, high, opened, close, volume = row
        if ts % 86400:
            raise ValueError("Time is not UTC midnight")
        d = date(1970, 1, 1) + int(ts // 86400) * DAY
        if not start <= d < end:
            continue  # API pages may include the end or dates before the requested range.
        if (not 0 < low <= opened <= high or not low <= close <= high
                or not 0 < volume * low < math.inf or d + DAY in bars):
            raise ValueError(f"Duplicate, illiquid or invalid candle {d}")
        bars[d + DAY] = Daily(high, low, close, low * volume)
    if len(bars) != (end - start).days:
        raise ValueError(f"Incomplete daily coverage in [{start}, {end})")
    return bars


def load_unseen(spec):
    tape = {s: {} for s in SYMBOLS}
    hashes = {}
    for s, start, end, name, url in requests(spec):
        path = ROOT / "public" / name
        receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
        raw = path.read_bytes()
        rows = json.loads(raw)
        if (receipt["url"] != url or receipt["lock"] != LOCK or receipt["rows"] != len(rows)
                or receipt["sha256"] != digest(raw)
                or datetime.fromisoformat(receipt["utc"]) <= datetime.fromisoformat(spec["locked_utc"])):
            raise ValueError(f"Archive receipt mismatch: {name}")
        part = parse_candles(rows, start, end)
        if tape[s].keys() & part.keys():
            raise ValueError("Overlapping archive")
        tape[s].update(part)
        hashes[name] = digest(raw)
    if tape[SYMBOLS[0]].keys() != tape[SYMBOLS[1]].keys():
        raise ValueError("Mismatched markets")
    return tape, hashes


def target(arm, eligible, sigma, held, seen, anchor):
    if arm not in ("stage_vol", "fixed4_vol", "full_vol") or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Unknown target or bad volatility")
    if not eligible:
        return 0.
    if arm == "stage_vol":
        w = .08 if held and seen > anchor else .02
    else:
        w = .04 if arm == "fixed4_vol" else .08
    return min(w, .002 / sigma) if sigma else w


def staged_order(tape, plan, arm, d, cash, inventory, anchors):
    cutoff = d - plan["lag_days"] * DAY
    prices = {s: tape[s][cutoff].close for s in inventory}
    nav = cash + sum(q * prices[s] for s, q in inventory.items())
    signals = {}
    for s, q in inventory.items():
        seen = prices[s]
        _, m28, m84, sigma, _ = features(tape[s], cutoff)
        w = target(arm, m28 > 0 and m84 > 0, sigma, q > 0, seen, anchors[s])
        delta = w * nav / seen - q
        if arm == "stage_vol" and q and seen <= anchors[s]:
            delta = min(delta, 0.)  # do not buy a dip to restore the 2% weight
        if q and w and abs(delta * seen / nav) <= plan["rebalance_band_pct"] / 100:
            delta = 0.
        signals[s] = dict(target=w, price_seen=seen, anchor=anchors[s], sigma=sigma,
                          m28=m28, m84=m84, quantity=delta)
    return dict(decision=str(d), as_of=str(cutoff), fill=str(d + DAY), signals=signals)


def simulate_staged(tape, plan, first, end, arm, case):
    initial = cash = plan["initial_usdt"]
    positions = dict.fromkeys(tape, 0.)
    anchors = dict.fromkeys(tape)
    fee = plan["fee_bps"] / 10000
    slip = plan["slip_bps"][case] / 10000
    days = set(order_days(first, end, plan))
    ledger, equity, decisions, pending = [], [], [], {}
    for offset in range((end - first).days + 1):
        d = first + offset * DAY
        if offset:
            high = cash + sum(q * tape[s][d].high for s, q in positions.items())
            low = cash + sum(q * tape[s][d].low for s, q in positions.items())
            if d == end:
                pending = {s: -q for s, q in positions.items()}
            before = len(ledger)
            cash = transact(tape, cash, positions, pending, d, fee, slip, ledger, plan)
            pending = {}
            for fill in ledger[before:]:
                s = fill["symbol"]
                if not positions[s]:
                    anchors[s] = None
                elif anchors[s] is None:
                    anchors[s] = fill["price"]
            nav = cash + sum(q * tape[s][d].close for s, q in positions.items())
            equity.append(dict(day=str(d), high=max(high, nav), low=min(low, nav), nav=nav))
        if d in days:
            order = staged_order(tape, plan, arm, d, cash, positions, anchors)
            decisions.append(order)
            pending = {s: x["quantity"] for s, x in order["signals"].items()}
    totals = audit_ledger(ledger, tape, initial, fee, slip)
    if abs(cash - totals["end_nav_usdt"]) > 1e-7 or any(anchors.values()) or pending:
        raise ValueError("Unsettled positions")
    dd = drawdown(((x["high"], x["low"]) for x in equity), initial)
    return dict(**totals, ledger=ledger, decisions=decisions, equity=equity, max_drawdown_pct=dd)


def periods(tape, first, end, ref):
    """Partition gross PnL by state known *before* each weekly trade, not eventual exit."""
    groups = {k: {"n": 0, "gross": 0., "profitable": 0} for k in ("entry", "above", "other")}
    for s in tape:
        q = 0.
        anchor = None
        for i, order in enumerate(ref["decisions"]):
            signal = order["signals"][s]
            new = not q
            q += signal["quantity"]
            if not q:
                anchor = None
                continue
            day = date.fromisoformat(order["fill"])
            next_day = min(end, day + 7 * DAY)
            if new:
                anchor = next(r["price"] for r in ref["ledger"] if r["symbol"] == s and r["day"] == str(day))
            key = "entry" if new else ("above" if signal["price_seen"] > anchor else "other")
            move = q * (tape[s][next_day].close - tape[s][day].close)
            groups[key]["n"] += 1
            groups[key]["gross"] += move
            groups[key]["profitable"] += move > 0
    if abs(sum(g["gross"] for g in groups.values()) - ref["gross_usdt"]) > 1e-6:
        raise ValueError(f"Weekly price attribution did not reconcile from {first}")
    return groups


def run_case(tape, plan, first, end, arm, case):
    try:
        if arm in ("cash", "buy_hold", "rules"):
            result = simulate(tape, plan, None, first, end, arm, case)
        else:
            result = simulate_staged(tape, plan, first, end, arm, case)
    except ValueError as exc:
        if str(exc) != "Unverified simulated fill size":
            raise
        # Do not treat an unfillable arm as cash or discard the corresponding date.
        return {"valid": False, "error": str(exc)}
    dd = result["max_drawdown_pct"]
    initial = plan["initial_usdt"]
    cagr = 100 * ((result["end_nav_usdt"] / initial) ** (365.25 / (end - first).days) - 1)
    return {**result, "valid": True, "cagr_pct": cagr, "cagr_dd": cagr / dd if dd else None}


def bundle(tape, original, scenarios, first, end):
    cases = {}
    for case, (fee, slip) in scenarios.items():
        plan = dict(original, assets=list(tape), fee_bps=fee, slip_bps={case: slip})
        cases[case] = {a: run_case(tape, plan, first, end, a, case) for a in ARMS}
    return {"first": str(first), "end": str(end), "cases": cases}


def short_pairs(groups, case):
    matched = []
    missing = []
    for g in groups:
        pair = [g["cases"][case][a] for a in PAIR]
        if all(r["valid"] for r in pair):
            matched.append(pair)
        else:
            missing.append(g["first"])
    summary = {}
    for col, a in enumerate(PAIR):
        vals = [p[col]["net_usdt"] for p in matched]
        summary[a] = dict(net=sum(vals), wins=sum(x > 0 for x in vals), losses=sum(x < 0 for x in vals),
                          max_dd=max((p[col]["max_drawdown_pct"] for p in matched), default=None))
    diff = [s["net_usdt"] - b["net_usdt"] for b, s in matched]
    return dict(matched=len(matched), missing=missing, **summary, better=sum(v > 0 for v in diff),
                worse=sum(v < 0 for v in diff), delta=sum(diff),
                without_best=sum(diff) - max(diff) if diff else None)


def evaluate(history, new):
    checks = {}
    for case, arms in new["continuous"]["cases"].items():
        b, s, v, f = [arms[a] for a in ARMS[:4]]
        checks[case + "_coverage"] = all(r["valid"] and r["cagr_dd"] is not None for r in (b, s, v, f))
        if checks[case + "_coverage"]:
            checks[case + "_net"] = s["net_usdt"] > max(0., b["net_usdt"], v["net_usdt"])
            checks[case + "_risk"] = (s["cagr_dd"] > b["cagr_dd"] and s["cagr_dd"] >= f["cagr_dd"]
                                      and s["max_drawdown_pct"] <= min(8., 1 + b["max_drawdown_pct"]))
        w = short_pairs(new["windows"], case)
        checks[case + "_short"] = (w["matched"] == 10 and w["stage_vol"]["wins"] > 5
                                   and w["without_best"] > 0 and max(w[a]["max_dd"] for a in PAIR) <= 8)
    w = short_pairs(history["windows"], "stress")
    checks["old_windows"] = w["matched"] == 39 and w["delta"] >= 0 and w["stage_vol"]["losses"] <= 15
    b, s = [history["continuous"]["cases"]["stress"][a] for a in PAIR]
    checks["recent"] = (s["valid"] and b["valid"] and s["net_usdt"] > b["net_usdt"]
                        and s["cagr_dd"] is not None and b["cagr_dd"] is not None
                        and s["cagr_dd"] > b["cagr_dd"]
                        and s["max_drawdown_pct"] <= min(8., 1 + b["max_drawdown_pct"]))
    older = history["old_train"]["cases"]["stress"]["stage_vol"]
    checks["old_train"] = older["valid"] and older["max_drawdown_pct"] <= 8
    return {"checks": checks, "pass": all(checks.values())}


def research():
    spec = frozen()
    plan = load_plan(OLD / "frozen-plan.json")
    tape = load_history(OLD / "market", plan)
    for asset, data in load_history(OLD / "calendar", plan).items():
        if data.keys() & tape[asset].keys():
            raise ValueError("Duplicate Binance input")
        tape[asset].update(data)
    saved = json.loads((OLD / "calendar/horizon-results.json").read_bytes())["windows"]
    losses = attribute(saved)
    prior = json.loads((OLD / "calendar/calendar-results.json").read_bytes())["continuous"]["2022-04-01"]
    prices = spec["costs_per_side_bps"]
    old_cost = {c: prices[c] for c in ("base", "stress")}

    def old(start, stop):
        return bundle(tape, plan, old_cost, date.fromisoformat(start), date.fromisoformat(stop))

    history = dict(quote="USDT", continuous=old("2022-04-01", "2026-10-01"),
                   old_train=old("2018-04-02", "2020-01-01"), windows=[])
    for start, cached in saved.items():
        stop = str(date.fromisoformat(start) + 42 * DAY)
        history["windows"].append(old(start, stop))
    for group in [history["continuous"], *history["windows"]]:
        ref = prior if group is history["continuous"] else saved[group["first"]]
        for case in old_cost:
            got = group["cases"][case]["rules"]
            if any(got[k] != v for k, v in ref["rules"][case].items()):
                raise ValueError("Frozen baseline did not reproduce")
        group["attribution"] = periods(tape, group["first"], date.fromisoformat(group["end"]),
                                       group["cases"]["stress"]["rules"])
    market, hashes = load_unseen(spec)
    cfg = spec["new_data"]
    start, end = date.fromisoformat(cfg["first"]), date.fromisoformat(cfg["end"])
    def unseen(a, b):
        return bundle(market, plan, prices, a, b)
    new = dict(quote="USD", hashes=hashes, bars={s: len(xs) for s, xs in market.items()},
               continuous=unseen(start, end),
               blocks=[unseen(date.fromisoformat(a), date.fromisoformat(b)) for a, b in cfg["subperiods"]],
               windows=[unseen(start + i * DAY, start + (i + 42) * DAY)
                        for i in range(0, (end - start).days - 41, 42)])
    return dict(lock=LOCK, assessment=evaluate(history, new), losses=losses, history=history, new=new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results.json", choices=["results.json", "repeat.json"])
    args = parser.parse_args()
    sys.addaudithook(no_network)
    data = research()
    raw = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with (ROOT / args.output).open("xb") as fp:
        fp.write(raw)
    print(digest(raw), data["assessment"])


if __name__ == "__main__":
    main()
