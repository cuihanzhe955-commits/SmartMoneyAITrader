"""Check archived fills, inventory, daily peaks and troughs separately from the simulator."""
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date

from scripts.research_weekly_staged import (
    DAY, LOCK, OLD, PAIR, ROOT, digest, frozen, load_history, load_plan, load_unseen,
    no_network, short_pairs,
)


def same(x, y):
    if not math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-7):
        raise ValueError(f"Accounting mismatch {x} vs {y}")


def audit(r, tape, first, end, rates):
    fee, adverse = [bp / 10000 for bp in rates]
    qty = dict.fromkeys(tape, 0.)
    by_day, order_qty = defaultdict(list), {}
    for order in r["decisions"]:
        d = date.fromisoformat(order["decision"])
        if not (order["as_of"] == str(d - 2 * DAY) and order["fill"] == str(d + DAY)
                and first <= d < end - DAY and (d - first).days % 7 == 0):
            raise ValueError("Unexpected decision clock")
        for symbol, signal in order["signals"].items():
            same(signal["price_seen"], tape[symbol][d - 2 * DAY].close)
            if signal["quantity"]:
                order_qty[str(d + DAY), symbol] = signal["quantity"]
    for row in r["ledger"]:
        by_day[row["day"]].append(row)
    initial = cash = peak = 10000.
    worst = gross = fees = slip = 0.
    trips = count = 0
    if len(r["equity"]) != (end - first).days:
        raise ValueError("Incomplete daily marks")
    for offset, mark in enumerate(r["equity"], 1):
        d = first + offset * DAY
        if str(d) != mark["day"]:
            raise ValueError("Date discontinuity")
        hi = cash + sum(tape[s][d].high * q for s, q in qty.items())
        lo = cash + sum(tape[s][d].low * q for s, q in qty.items())
        for row in by_day.pop(str(d), []):
            s, q = row["symbol"], row["units"]
            same(q, -qty[s] if d == end else order_qty.pop((str(d), s)))
            bar = tape[s][d]
            ref = bar.close
            signed_flow = ref * q
            friction = abs(signed_flow) * adverse
            commission = fee * abs(signed_flow + friction)
            if bar.quote < 1e6 or abs(signed_flow + friction) > bar.quote * .001:
                raise ValueError("Ineligible settlement")
            qty[s] += q
            trips += q < 0 and abs(qty[s]) < 1e-10
            gross -= signed_flow
            fees += commission
            slip += friction
            cash -= signed_flow + friction + commission
            count += 1
            same(row["reference"], ref)
            same(row["price"] * q, signed_flow + friction)
            same(row["cash"], cash)
            same(row["fee"], commission)
            same(row["slippage"], friction)
            if qty[s] < -1e-10 or cash < 0:
                raise ValueError("Negative available inventory")
        nav = cash + sum(tape[s][d].close * q for s, q in qty.items())
        same(nav, mark["nav"])
        same(max(hi, nav), mark["high"])
        same(min(lo, nav), mark["low"])
        peak = max(peak, nav, hi)
        worst = max(worst, 100 * (peak - min(lo, nav)) / peak)
    if by_day or order_qty or any(abs(q) > 1e-10 for q in qty.values()):
        raise ValueError("Unmatched order, fill or inventory")
    for key, value in dict(gross_usdt=gross, fees_usdt=fees, slippage_usdt=slip,
                           max_drawdown_pct=worst, net_usdt=cash-initial, end_nav_usdt=cash,
                           fills=count, round_trips=trips).items():
        same(r[key], value)
    return count


def diagnostics(data):
    stats = {}
    for kind, section in (("history", data["history"]), ("new", data["new"])):
        stats[kind] = {c: short_pairs(section["windows"], c) for c in section["continuous"]["cases"]}
    by_sign = defaultdict(Counter)
    for g in data["history"]["windows"]:
        b, s = [g["cases"]["stress"][a] for a in PAIR]
        sign = "loss" if b["net_usdt"] < 0 else "gain" if b["net_usdt"] > 0 else "flat"
        z = by_sign[sign]
        z.update(count=1, original=b["net_usdt"], staged=s["net_usdt"],
                 improved=int(s["net_usdt"] > b["net_usdt"]), flipped=int(s["net_usdt"] * b["net_usdt"] < 0))
        for k, q in g["attribution"].items():
            z[k + "_gross"] += q["gross"]
            z[k + "_n"] += q["n"]
        entries = Counter()
        positions = Counter()
        for row in b["ledger"]:
            sym = row["symbol"]
            if positions[sym] == 0 and row["units"] > 0:
                entries[sym] += 1
            positions[sym] += row["units"]
            if row["day"] != g["end"] and not positions[sym]:
                signal = next(j for j in b["decisions"] if j["fill"] == row["day"])["signals"][sym]
                z["exit_price_gap"] += -row["units"] * (row["reference"] - signal["price_seen"])
        z["reentries"] += sum(n - 1 for n in entries.values())
    stats["by_sign"] = by_sign
    return stats


def addition_gaps(groups, tape, scenario):
    """Descriptive only. Never use the fill reference to decide whether to add."""
    counts = {"below_or_equal": Counter(), "above": Counter()}
    for group in groups:
        arms = group["cases"][scenario]
        if not all(arms[a]["valid"] for a in PAIR):
            continue
        r = arms["stage_vol"]
        signals = {j["fill"]: j["signals"] for j in r["decisions"]}
        for row in r["ledger"]:
            if row["units"] <= 0:
                continue
            s = row["symbol"]
            signal = signals[row["day"]][s]
            anchor = signal["anchor"]
            if anchor is None:
                continue
            if signal["price_seen"] <= anchor:
                raise ValueError("Addition after known loss")
            state = "below_or_equal" if row["reference"] <= anchor else "above"
            end = min(date.fromisoformat(row["day"]) + 7 * DAY, date.fromisoformat(group["end"]))
            gross = row["units"] * (tape[s][end].close - row["reference"])
            counts[state].update(count=1, next_mark_gross=gross, gains=int(gross > 0))
    return counts


def main():
    sys.addaudithook(no_network)
    spec = frozen()
    raw = (ROOT / "results.json").read_bytes()
    data = json.loads(raw)
    new, hashes = load_unseen(spec)
    if data["lock"] != LOCK or hashes != data["new"]["hashes"]:
        raise ValueError("Inputs changed")
    plan = load_plan(OLD / "frozen-plan.json")
    old = load_history(OLD / "market", plan)
    for s, candles in load_history(OLD / "calendar", plan).items():
        old[s].update(candles)
    totals = Counter()
    for name, tape in (("history", old), ("new", new)):
        study = data[name]
        groups = [study["continuous"], *study["windows"]]
        groups.extend(study["blocks"] if name == "new" else [study["old_train"]])
        for g in groups:
            for scenario, arms in g["cases"].items():
                rates = spec["costs_per_side_bps"][scenario]
                for r in arms.values():
                    if not r["valid"]:
                        if set(r) != {"valid", "error"} or r["error"] != "Unverified simulated fill size":
                            raise ValueError("Unexpected rejection")
                        totals["rejected"] += 1
                        continue
                    totals["fills"] += audit(r, tape, date.fromisoformat(g["first"]),
                                             date.fromisoformat(g["end"]), rates)
                    totals["reconciled"] += 1
    bounds = {}
    for day in ("2016-10-04", "2017-02-07"):
        bar = new["ETH-USD"][date.fromisoformat(day)]
        bounds[day] = [bar.quote, bar.quote / bar.low * bar.high]
    windows = data["history"]["windows"]
    losses = [g for g in windows if g["cases"]["stress"]["rules"]["net_usdt"] < 0]
    gaps = dict(losses=addition_gaps(losses, old, "stress"),
                all_39=addition_gaps(windows, old, "stress"),
                continuous=addition_gaps([data["history"]["continuous"]], old, "stress"),
                matched=addition_gaps(data["new"]["windows"], new, "venue_stress"))
    print(json.dumps(dict(sha256=digest(raw), totals=totals, eth_quote_bounds=bounds,
                          stats=diagnostics(data), addition_gaps=gaps), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
