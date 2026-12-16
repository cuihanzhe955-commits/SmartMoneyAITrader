"""Independently reconcile weekly spot replay evidence from the frozen plan and ZIPs."""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile


DAY = timedelta(days=1)
EPOCH = date(1970, 1, 1)
DATA = "https://data.binance.vision/data/spot/monthly/klines"
AMOUNTS = ("gross_usdt", "fees_usdt", "slippage_usdt", "net_usdt")


def require(condition, context):
    if not condition:
        raise ValueError(f"Audit mismatch: {context}")


def equal(first, second, context):
    require(math.isclose(first, second, rel_tol=1e-10, abs_tol=1e-7),
            f"{context}: {first!r} != {second!r}")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_market(market, plan, result):
    raw = (market / "data-manifest.json").read_bytes()
    require(digest(raw) == result["manifest_sha256"], "manifest digest")
    manifest = json.loads(raw)
    tape = {symbol: {} for symbol in plan["assets"]}
    for entry in manifest:
        symbol, month = entry["symbol"], entry["month"]
        name = f"{symbol}-1d-{month}.zip"
        path = market / name
        require(entry["file"] == name and entry["url"] == f"{DATA}/{symbol}/1d/{name}",
                f"archive identity {name}")
        archive_bytes = path.read_bytes()
        publish_hash, publish_name = path.with_suffix(".zip.CHECKSUM").read_text("ascii").split()
        require(digest(archive_bytes) == entry["sha256"] == publish_hash.lower()
                and publish_name.lstrip("*") == name, f"publisher digest {name}")
        year, month_number = map(int, month.split("-"))
        count = calendar.monthrange(year, month_number)[1]
        expected_open = date(year, month_number, 1)
        with ZipFile(io.BytesIO(archive_bytes)) as archive:
            member, = archive.namelist()
            require(member == name.replace(".zip", ".csv"), f"archive member {name}")
            with archive.open(member) as data:
                rows = list(csv.reader(io.TextIOWrapper(data, encoding="utf-8-sig")))
        if rows and rows[0][0] in ("open_time", "openTime"):
            rows = rows[1:]
        require(len(rows) == count == entry["days"], f"daily coverage {name}")
        for offset, row in enumerate(rows):
            opening = int(row[0])
            ticks = 86_400_000_000 if opening >= 100_000_000_000_000 else 86_400_000
            day = expected_open + offset * DAY
            require(opening == (day - EPOCH).days * ticks and int(row[6]) == opening + ticks - 1,
                    f"UTC alignment {name} on {day}")
            price, high, low, close = map(float, row[1:5])
            quote = float(row[7])
            require(0 < low <= min(price, close) <= max(price, close) <= high < math.inf
                    and 0 < quote < math.inf and int(row[8]) > 0, f"OHLC/liquidity {name} on {day}")
            ended = day + DAY
            require(ended not in tape[symbol], f"duplicate bar {symbol} on {ended}")
            tape[symbol][ended] = (close, high, low, quote)
    return tape, len(manifest)


def regime(tape, start, end):
    change = statistics.mean(bars[end][0] / bars[start][0] - 1 for bars in tape.values())
    daily = [
        statistics.mean(math.log(bars[day][0] / bars[day - DAY][0]) for bars in tape.values())
        for offset in range(1, (end - start).days + 1)
        for day in (start + offset * DAY,)
    ]
    volatility = statistics.stdev(daily)
    trend = "up" if change > .1 else "down" if change < -.1 else "flat"
    return {"change": change, "volatility": volatility, "trend": trend,
            "high_volatility": volatility >= .03}


def validate_signal(signal, symbol, tape, cutoff, plan, arm, model, nav, held):
    marks = tape[symbol]
    close = marks[cutoff][0]
    trailing = [marks[cutoff - i * DAY][0] for i in range(29)]
    features = [math.log(close / marks[cutoff - i * DAY][0]) for i in (7, *plan["lookback_days"])]
    features.extend((statistics.stdev(math.log(a / b) for a, b in zip(trailing, trailing[1:])),
                     close / max(trailing[:28]) - 1))
    require(len(signal["features"]) == len(features), f"feature count {symbol} {cutoff}")
    for expected, stored in zip(features, signal["features"]):
        equal(expected, stored, f"feature {symbol} {cutoff}")
    equal(close, signal["price_seen"], f"available close {symbol} {cutoff}")
    target = plan["target_pct_per_asset"] / 100
    if arm != "buy_hold" and min(features[1:3]) <= 0:
        target = 0.0
    if arm == "local_ml":
        delta = model["weights"][0] + math.fsum(
            ((val - avg) / sd) * weight for val, avg, sd, weight
            in zip(features, model["mean"], model["scale"], model["weights"][1:])
        )
        score = 1 / (1 + math.exp(-max(-35, min(35, delta))))
        equal(score, signal["model_score"], f"model score {symbol} {cutoff}")
        if score < .5:
            target /= 2
    else:
        require(signal["model_score"] is None, f"non-ML score {symbol} {cutoff}")
    equal(target, signal["target"], f"target {symbol} {cutoff}")
    quantity = target * nav / close - held
    if held and target and abs(quantity) * close <= plan["rebalance_band_pct"] / 100 * nav:
        quantity = 0.0
    equal(quantity, signal["quantity"], f"requested quantity {symbol} {cutoff}")


def drawdown(marks, initial):
    peak = initial
    worst = 0.0
    for high, low in marks:
        peak = max(high, peak)
        worst = max(worst, 100 * (peak - low) / peak)
    return worst


def reconcile(tape, plan, model, start, end, arm, scenario, stored):
    initial = cash = plan["initial_usdt"]
    fee_rate = plan["fee_bps"] / 10000
    slip_rate = plan["slip_bps"][scenario] / 10000
    assets = plan["assets"]
    holdings = dict.fromkeys(assets, 0.0)
    by_symbol = {symbol: dict.fromkeys(AMOUNTS, 0.0) for symbol in assets}
    dates = [start + i * DAY for i in range((end - start).days + 1)]
    decisions = dates[:-2:plan["decision_spacing_days"]]
    if arm == "cash":
        decisions = []
    elif arm == "buy_hold":
        decisions = decisions[:1]
    require([str(d) for d in decisions] == [row["decision"] for row in stored["decisions"]],
            "scheduled decisions")
    decisions = dict(zip(decisions, stored["decisions"]))
    require([str(d) for d in dates[1:]] == [row["day"] for row in stored["equity"]],
            "daily equity dates")
    equity = dict(zip(dates[1:], stored["equity"]))
    market_marks, close_marks, notionals = [], [], []
    expected_fills = {}
    fill_index = completed = 0
    for d in dates:
        if d in equity:
            high = cash + math.fsum(holdings[s] * tape[s][d][1] for s in assets)
            low = cash + math.fsum(holdings[s] * tape[s][d][2] for s in assets)
            if d == end:
                require(not expected_fills, "signal fill overlaps closeout")
                expected_fills = {s: -holdings[s] for s in assets}
            trades = sorted((s for s, q in expected_fills.items() if q),
                            key=expected_fills.__getitem__)
            for s in trades:
                require(fill_index < len(stored["ledger"]), f"missing fill {s} {d}")
                fill = stored["ledger"][fill_index]
                quantity = expected_fills[s]
                require((fill["symbol"], fill["day"]) == (s, str(d)), f"fill order {s} {d}")
                equal(fill["units"], quantity, f"fill quantity {s} {d}")
                close, _, _, quote = tape[s][d]
                adverse_change = close * slip_rate
                fill_price = close + math.copysign(adverse_change, quantity)
                notional = abs(quantity * fill_price)
                fee = fee_rate * notional
                slip = abs(quantity) * adverse_change
                signed_reference = quantity * close
                cash -= signed_reference + fee + slip
                holdings[s] += quantity
                require(cash >= -1e-7 and holdings[s] >= -1e-10, "unfunded fill")
                require(quote >= plan["min_daily_quote_usdt"]
                        and 100 * notional / quote <= plan["max_participation_pct"],
                        f"participation {s} {d}")
                for key, amount in (("reference", close), ("price", fill_price), ("fee", fee),
                                    ("slippage", slip), ("cash", cash)):
                    equal(fill[key], amount, f"fill {key} {s} {d}")
                by_symbol[s]["gross_usdt"] -= signed_reference
                by_symbol[s]["fees_usdt"] += fee
                by_symbol[s]["slippage_usdt"] += slip
                completed += quantity < 0 and abs(holdings[s]) < 1e-10
                notionals.append(notional)
                fill_index += 1
            expected_fills = {}
            close_nav = cash + math.fsum(holdings[s] * tape[s][d][0] for s in assets)
            high, low = max(high, close_nav), min(low, close_nav)
            for key, amount in (("nav", close_nav), ("high", high), ("low", low)):
                equal(equity[d][key], amount, f"daily {key} {d}")
            close_marks.append((close_nav, close_nav))
            market_marks.append((high, low))
        if d in decisions:
            decision = decisions[d]
            cutoff = d - plan["lag_days"] * DAY
            require((decision["as_of"], decision["fill"]) == (str(cutoff), str(d + DAY))
                    and list(decision["signals"]) == assets, f"signal timing and identity {d}")
            nav = cash + math.fsum(holdings[s] * tape[s][cutoff][0] for s in assets)
            for s, signal in decision["signals"].items():
                validate_signal(signal, s, tape, cutoff, plan, arm, model, nav, holdings[s])
            expected_fills = {s: data["quantity"] for s, data in decision["signals"].items()}
    require(not expected_fills and fill_index == len(stored["ledger"]), "extra fills")
    require(all(abs(qty) < 1e-10 for qty in holdings.values()), "ending inventory")
    for amounts in by_symbol.values():
        amounts["net_usdt"] = amounts["gross_usdt"] - amounts["fees_usdt"] - amounts["slippage_usdt"]
    score = {key: sum(values[key] for values in by_symbol.values()) for key in AMOUNTS}
    score.update(end_nav_usdt=cash, fills=fill_index, round_trips=completed,
                 max_drawdown_pct=drawdown(market_marks, initial),
                 close_drawdown_pct=drawdown(close_marks, initial),
                 funding_usdt=0, model_api_usdt=0)
    equal(cash - initial, score["net_usdt"], "cost-adjusted cash")
    for key, amount in score.items():
        equal(stored[key], amount, key)
    score.update(by_symbol=by_symbol, min_fill_notional_usdt=min(notionals, default=None))
    return score, market_marks


def aggregate(records, plan, arm, cost):
    rows = [record["cases"][arm][cost] for record in records]
    worst = max(row["max_drawdown_pct"] for row in rows)
    net = [row["net_usdt"] for row in rows]
    summed = math.fsum(net)
    sorted_rows = sorted(zip(net, records), key=lambda row: row[0], reverse=True)
    top_two = [{"start": record["start"], "net_usdt": profit} for profit, record in sorted_rows[:2]]
    mark_groups = {kind: [
        i for i, record in enumerate(records)
        if record["regime"]["trend"] == kind
        or (kind == "high_volatility" and record["regime"]["high_volatility"])
    ] for kind in ("up", "down", "flat", "high_volatility")}
    initial = balance = plan["initial_usdt"]
    joined_marks = []
    for row, record in zip(rows, records):
        factor = balance / initial
        joined_marks.extend((h * factor, l * factor) for h, l in record["_marks"][arm][cost])
        balance += row["net_usdt"] * factor
    chain_dd = drawdown(joined_marks, initial)
    positive = sum(amount > 1e-7 for amount in net)
    traded = sum(row["fills"] > 0 for row in rows)
    median = statistics.median(net)
    ex_best = summed - sorted_rows[0][0]
    passed = (summed > 0 and ex_best > 0 and median > 0 and positive >= plan["positive_windows"]
              and traded >= plan["min_traded_windows"] and max(worst, chain_dd) <= plan["max_drawdown_pct"])
    summary = {"net_usdt": summed, "chained_return_pct": 100 * (balance / initial - 1),
               "median_usdt": median, "net_ex_best_usdt": ex_best, "positive": positive, "traded": traded,
               "chained_dd_pct": chain_dd, "worst_window_dd_pct": worst, "passed": passed}
    summary.update(
        top_two=top_two,
        top_two_share_of_net_pct=(100 * sum(row["net_usdt"] for row in top_two) / summed if summed else None),
        net_ex_top_two_usdt=summed - sum(row["net_usdt"] for row in top_two),
        regimes={kind: {"windows": len(idx), **{key: math.fsum(rows[i][key] for i in idx) for key in AMOUNTS}}
                 for kind, idx in mark_groups.items()},
        by_symbol={s: {key: math.fsum(row["by_symbol"][s][key] for row in rows) for key in AMOUNTS}
                   for s in plan["assets"]},
        min_fill_notional_usdt=min((r["min_fill_notional_usdt"] for r in rows
                                    if r["min_fill_notional_usdt"] is not None), default=None),
    )
    return summary


def audit(root):
    raw_plan = (root / "frozen-plan.json").read_bytes()
    raw_results = (root / "results.json").read_bytes()
    plan, study = json.loads(raw_plan), json.loads(raw_results)
    require(digest(raw_plan) == study["protocol_sha256"], "frozen protocol digest")
    require(digest(canonical(study["model"])) == study["model_sha256"], "fitted model digest")
    tape, count = read_market(root / "market", plan, study)
    require([[w["start"], w["end"]] for w in study["windows"]] == plan["validation_utc_exclusive_end"],
            "frozen window boundaries")
    records = []
    for w in study["windows"]:
        start, end = date.fromisoformat(w["start"]), date.fromisoformat(w["end"])
        info = regime(tape, start, end)
        for key, val in info.items():
            if type(val) is float:
                equal(w["regime"][key], val, f"regime {key}")
            else:
                require(w["regime"][key] == val, f"regime {key}")
        cases, marks = {}, {}
        require(set(w["cases"]) == set(plan["comparators"]), "comparator coverage")
        for arm in plan["comparators"]:
            cases[arm], marks[arm] = {}, {}
            require(set(w["cases"][arm]) == set(plan["slip_bps"]), "cost coverage")
            for cost in plan["slip_bps"]:
                try:
                    cases[arm][cost], marks[arm][cost] = reconcile(
                        tape, plan, study["model"], start, end, arm, cost, w["cases"][arm][cost])
                except ValueError as exc:
                    raise ValueError(f"{start} {arm} {cost}: {exc}") from exc
        records.append({"start": str(start), "end": str(end), "regime": info, "cases": cases, "_marks": marks})
    summary = {arm: {cost: aggregate(records, plan, arm, cost) for cost in plan["slip_bps"]}
               for arm in plan["comparators"]}
    for arm, costs in study["summary"].items():
        for cost, stored in costs.items():
            for key, val in stored.items():
                derived = summary[arm][cost][key]
                if isinstance(val, float):
                    equal(val, derived, f"summary {arm} {cost} {key}")
                else:
                    require(val == derived, f"summary {arm} {cost} {key}")
    require(study["eligible_for_forward"] == all(s["passed"] for s in summary[plan["primary"]].values()),
            "historical gate")
    for record in records:
        record.pop("_marks")
    return {"results_sha256": digest(raw_results), "protocol_sha256": digest(raw_plan), "archives_checked": count,
            "bars_checked": sum(map(len, tape.values())),
            "cases_reconciled": len(records) * len(plan["comparators"]) * len(plan["slip_bps"]),
            "windows": records, "summary": summary}


def audit_diagnostics(root):
    """Verify the extra ledgers without using any of the simulator's accounting code."""
    inputs = root / "calendar"
    summary = audit(root)
    plan = json.loads((root / "frozen-plan.json").read_bytes())
    historical = json.loads((root / "results.json").read_bytes())
    calendar_scores = json.loads((inputs / "calendar-results.json").read_bytes())
    cycles = json.loads((inputs / "horizon-results.json").read_bytes())
    require(calendar_scores["holdout_sha256"] == summary["results_sha256"], "different primary scores")
    require(calendar_scores["supplement_sha256"] == cycles["supplement_sha256"], "different inputs")
    require(digest((inputs / "calendar-lock.json").read_bytes()) == calendar_scores["calendar_sha256"],
            "calendar specification")
    require(digest((inputs / "horizon-lock.json").read_bytes()) == cycles["specification_sha256"],
            "horizon specification")
    tape, count = read_market(root / "market", plan, historical)
    extra, more = read_market(inputs, plan, {"manifest_sha256": calendar_scores["supplement_sha256"]})
    for s in tape:
        require(not set(tape[s]).intersection(extra[s]), "overlapping supplement")
        tape[s].update(extra[s])
    end = date(2026, 10, 1)
    monday = date(2022, 4, 4)
    ledgers = []

    def add(category, a, b, group):
        for arm in plan["comparators"]:
            for scenario in plan["slip_bps"]:
                score, _ = reconcile(tape, plan, historical["model"], a, b, arm, scenario,
                                     group[arm][scenario])
                ledgers.append({"sample": category, "start": str(a), "end": str(b),
                                "arm": arm, "cost": scenario, **score})

    gaps = calendar_scores["supplementary_quarters"]
    all_quarters = sorted(gaps + historical["windows"], key=lambda w: w["start"])
    require(len(all_quarters) == 27 and all_quarters[0]["start"] == "2020-01-01"
            and all_quarters[-1]["end"] == str(end)
            and all(x["end"] == y["start"] for x, y in zip(all_quarters, all_quarters[1:])),
            "27 calendar quarters")
    for w in gaps:
        add("supplement", date.fromisoformat(w["start"]), date.fromisoformat(w["end"]), w["cases"])
    for a in (date(2020, 1, 1), date(2022, 4, 1)):
        add("continuous", a, end, calendar_scores["continuous"][str(a)])
    span = DAY * plan["forward"]["days"]
    periods = (end - monday) // span
    require(len(cycles["windows"]) == periods and len(cycles["offsets"]) == 7, "horizon coverage")
    for i in range(periods):
        a = monday + i * span
        add("42_days", a, a + span, cycles["windows"][str(a)])
    for i in range(7):
        a = monday + i * DAY
        add("offset", a, end, cycles["offsets"][str(a)])
    return {"archives_checked": count + more, "bars_checked": sum(map(len, tape.values())),
            "cases_reconciled": summary["cases_reconciled"] + len(ledgers),
            "primary_cases": summary["cases_reconciled"], "diagnostic_cases": len(ledgers),
            "diagnostics": ledgers}


def offline_guard(event, _args):
    if event.startswith("socket."):
        raise RuntimeError("The independent spot audit uses local archives only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(offline_guard)
    report = audit_diagnostics(args.root) if args.diagnostics else audit(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Reconciled {report['cases_reconciled']} cases against {report['archives_checked']} archives "
          f"and {report['bars_checked']} daily bars.")


if __name__ == "__main__":
    main()
