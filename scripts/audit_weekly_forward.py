"""Read-only independent check for the frozen weekly spot pilot. Never writes decisions."""
from __future__ import annotations

import csv
import json
import math
import sys
from datetime import UTC, date, datetime
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from scripts.audit_weekly_spot import (
    DAY, EPOCH, audit, canonical, digest, equal, offline_guard, reconcile, regime, require, validate_signal,
)

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "dec12-weekly-spot"
ANCHOR = "c1966f0613b3ebff029c2d6bc268308d4a9e2ee87ec35b5aacf3460c3d44ad4d"
DAILY = "https://data.binance.vision/data/spot/daily/klines"


def strict_json(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON member")
        return obj

    value = json.loads(raw, object_pairs_hook=unique)
    canonical(value)  # Reject NaN/Infinity, including overflowing JSON exponents.
    return value


def utc_day(day):
    return datetime.combine(day, datetime.min.time(), UTC)


def timestamp(value):
    value = datetime.fromisoformat(value)
    require(value.tzinfo is not None and not value.utcoffset(), "expected a UTC timestamp")
    return value


def daily_evidence(market, asset, opened, clock, known):
    """Read a single UTC day without the collector or the simulator's candle parser."""
    name = f"{asset}-1d-{opened}.zip"
    raw = (market / name).read_bytes()
    claim, label = (market / (name + ".CHECKSUM")).read_text("ascii").split()
    receipt_file = market / (name + ".receipt.json")
    proof = receipt_file.read_bytes()
    if receipt_file.name in known:
        require(digest(proof) == known[receipt_file.name], f"changed warm-up receipt {name}")
    row = strict_json(proof)
    require(set(row) == {"url", "received_utc", "sha256"} and
            row["url"] == f"{DAILY}/{asset}/1d/{name}" and
            label.lstrip("*") == name and claim.lower() == row["sha256"] == digest(raw),
            f"feed identity/checksum {name}")
    received = timestamp(row["received_utc"])
    require(utc_day(opened + DAY) <= received <= clock, f"impossible receipt time {name}")
    with ZipFile(BytesIO(raw)) as bundle:
        member, = bundle.infolist()
        require(member.filename == name[:-4] + ".csv" and member.file_size <= 64_000, name)
        with bundle.open(member) as stream:
            rows = list(csv.reader(TextIOWrapper(stream, encoding="utf-8-sig")))
    if rows and rows[0][0] in ("open_time", "openTime"):
        rows = rows[1:]
    require(len(rows) == 1 and len(rows[0]) >= 9, f"expected one daily candle {name}")
    fields = rows[0]
    ticks = 86_400_000_000 if int(fields[0]) >= 10 ** 14 else 86_400_000
    epoch = (opened - EPOCH).days * ticks
    require((int(fields[0]), int(fields[6])) == (epoch, epoch + ticks - 1), f"daily boundaries {name}")
    price, high, low, close = map(float, fields[1:5])
    volume = float(fields[7])
    require(0 < low <= min(price, close) <= max(price, close) <= high < math.inf and
            0 < volume < math.inf and int(fields[8]) > 0, f"daily price/volume {name}")
    return (close, high, low, volume), received, digest(canonical(row))


def check_pending(tape, plan, model, packets):
    """Check each pre-fill instruction even when the last fill candle does not exist."""
    for arm in plan["comparators"]:
        for cost, slippage in plan["slip_bps"].items():
            cash = plan["initial_usdt"]
            held = dict.fromkeys(plan["assets"], 0.0)
            for index, packet in enumerate(packets):
                if arm not in packet["orders"]:
                    continue
                d = date.fromisoformat(packet["decision"])
                cutoff = d - plan["lag_days"] * DAY
                orders = packet["orders"][arm]
                require(set(orders) == set(plan["slip_bps"]), f"incomplete costs {d} {arm}")
                order = orders[cost]
                require(order["decision"] == str(d) and order["fill"] == str(d + DAY)
                        and order["as_of"] == str(cutoff) and set(order["signals"]) == set(held),
                        f"order clock/identity {d}")
                nav = cash + math.fsum(q * tape[s][cutoff][0] for s, q in held.items())
                for s, signal in order["signals"].items():
                    validate_signal(signal, s, tape, cutoff, plan, arm, model, nav, held[s])
                # A later weekly instruction can only depend on already settled orders.
                if index + 1 == len(packets):
                    continue
                for s, signal in sorted(order["signals"].items(), key=lambda part: part[1]["quantity"]):
                    q = signal["quantity"]
                    if not q:
                        continue
                    close, _, _, volume = tape[s][d + DAY]
                    amount = q * close * (1 + math.copysign(slippage / 10000, q))
                    require(volume >= plan["min_daily_quote_usdt"] and
                            abs(amount) * 100 <= plan["max_participation_pct"] * volume, "illiquid fill")
                    cash -= amount + abs(amount) * plan["fee_bps"] / 10000
                    held[s] += q
                    require(cash >= -1e-7 and held[s] >= -1e-10, "unfunded instruction")


def verify_final(tape, plan, model, historical, packets, final, start, end):
    """Rebuild the cash path from reference prices and compare both gates independently."""
    require(set(final["cases"]) == set(plan["comparators"]), "missing comparison")
    for key, value in regime(tape, start, end).items():
        if isinstance(value, float):
            equal(value, final["regime"][key], f"regime {key}")
        else:
            require(final["regime"][key] == value, f"regime {key}")
    cases = {}
    for arm in plan["comparators"]:
        cases[arm] = {}
        require(set(final["cases"][arm]) == set(plan["slip_bps"]), f"costs {arm}")
        for cost in plan["slip_bps"]:
            result = final["cases"][arm][cost]
            signed = [p["orders"][arm][cost] for p in packets if arm in p["orders"]]
            require(canonical(signed) == canonical(result["decisions"]), "unrecorded order or changed decision")
            cases[arm][cost], _ = reconcile(tape, plan, model, start, end, arm, cost, result)
    passed = {}
    for arm in ("rules", "local_ml"):
        passed[arm] = all(historical[arm][cost]["passed"] and row["net_usdt"] > 0
                          and row["round_trips"] >= plan["forward"]["min_round_trips"]
                          and row["max_drawdown_pct"] <= plan["max_drawdown_pct"]
                          for cost, row in cases[arm].items())
    better_net = all(sample["local_ml"][cost]["net_usdt"] > sample["rules"][cost]["net_usdt"]
                     for sample in (historical, cases) for cost in plan["slip_bps"])
    better_drawdown = all(sample["local_ml"][cost][key] < sample["rules"][cost][key]
                          for sample, key in ((historical, "chained_dd_pct"), (cases, "max_drawdown_pct"))
                          for cost in plan["slip_bps"])
    improvement = all(passed.values()) and (better_net or better_drawdown)
    require(canonical(passed) == canonical(final["passed"]) and final["primary_passed"] is passed["rules"]
            and final["model_increment"] is improvement, "unsubstantiated profitability or model gain")
    return {"primary_passed": passed["rules"], "model_increment": improvement, "cases": cases}


def audit_state(folder, plan, model, historical_summary, history_hash, observer_hash, known_receipts, clock):
    start, end = (date.fromisoformat(plan["forward"][k]) for k in ("start", "end"))
    require((end - start).days == plan["forward"]["days"], "duration")
    expected = [start + i * DAY for i in range(0, (end - start).days - 1, plan["decision_spacing_days"])]
    files = sorted(folder.glob("decision-*.json"))
    require([f.name for f in files] == [f"decision-{d}.json" for d in expected[:len(files)]],
            "gap, unscheduled or duplicated decision")
    if len(files) < len(expected):
        require(clock < utc_day(expected[len(files)] + DAY), "missed a mandatory observation")
    final_path = folder / "final.json"
    closed = final_path.exists()
    require(not closed or (clock >= utc_day(end) and len(files) == len(expected)), "premature final report")
    cutoff = (expected[len(files) - 1] if files else start) - plan["lag_days"] * DAY
    last_close = end if closed else cutoff
    opened = start - (max(plan["lookback_days"]) + plan["lag_days"] + 1) * DAY
    tape = {s: {} for s in plan["assets"]}
    feed = {}
    while opened < last_close:
        for asset in tape:
            try:
                bar, received, proof = daily_evidence(folder / "market", asset, opened, clock, known_receipts)
            except (OSError, BadZipFile, csv.Error, KeyError, IndexError) as exc:
                raise ValueError(f"Unavailable or malformed evidence for {asset} {opened}: {exc}") from exc
            tape[asset][opened + DAY] = bar
            feed[f"{asset}-1d-{opened}.zip"] = (opened + DAY, received, proof)
        opened += DAY
    require(set(known_receipts) <= {name + ".receipt.json" for name in feed}, "unknown warm-up source")

    def coverage(through, observed):
        selected = {name: raw for name, (close, receipt, raw) in feed.items()
                    if close <= through and receipt <= observed}
        require(len(selected) == len(tape) * ((through - start).days + max(plan["lookback_days"])
                                             + plan["lag_days"] + 1), "missing or late feed")
        return {"archives": len(selected), "sha256": digest(canonical(selected))}

    chain = history_hash
    records = []
    for path, d in zip(files, expected):
        record = strict_json(path.read_bytes())
        stamp = timestamp(record["recorded_utc"])
        saved = datetime.fromtimestamp(path.stat().st_mtime, UTC)
        for t in (stamp, saved):
            require(utc_day(d) <= t < utc_day(d + DAY) and t <= clock, f"pre-fill evidence time {d}")
        as_of = d - plan["lag_days"] * DAY
        require(record["parent"] == chain and record["historical_sha256"] == history_hash
                and record["runner_sha256"] == observer_hash and record["decision"] == str(d)
                and record["as_of"] == str(as_of), f"decision provenance {d}")
        require(record["feed"] == coverage(as_of, min(stamp, saved)), f"decision inputs {d}")
        arms = {"rules", "local_ml", "buy_hold"} if d == start else {"rules", "local_ml"}
        require(set(record["orders"]) == arms, f"recorded arms {d}")
        chain = digest(canonical(record))
        records.append(record)
    check_pending(tape, plan, model, records)
    report = {"status": "OBSERVING" if records else "WAITING", "primary_passed": None,
              "observed": len(records), "required": len(expected), "archives": len(feed),
              "chain": chain, "model_increment": None,
              "next_utc": str(expected[len(records)] if len(records) < len(expected) else end)}
    if not closed:
        if clock >= utc_day(end):
            report["status"] = "AWAITING_FINAL"
        elif len(records) < len(expected) and clock >= utc_day(expected[len(records)]):
            report["status"] = "DUE"
        return report
    final = strict_json(final_path.read_bytes())
    saved = datetime.fromtimestamp(final_path.stat().st_mtime, UTC)
    require(utc_day(end) <= saved <= clock and final["feed"] == coverage(end, saved),
            "final receipt set or time")
    require(final["last_decision_sha256"] == chain and final["historical_sha256"] == history_hash,
            "wrong decision head")
    report.update(verify_final(tape, plan, model, historical_summary, records, final, start, end))
    report.update(status="VERIFIED", next_utc=None)
    return report


def inspect(root):
    manifest = (root / "verified-evidence.sha256").read_bytes()
    require(digest(manifest) == ANCHOR, "changed pre-pilot manifest")
    anchors = {line.split("  ", 1)[1]: line[:64] for line in manifest.decode("utf-8").splitlines()}
    frozen = {}
    for filename in ("frozen-plan.json", "results.json"):
        raw = (root / filename).read_bytes()
        require(digest(raw) == anchors[f"artifacts/dec12-weekly-spot/{filename}"], filename)
        frozen[filename] = strict_json(raw)
    for filename in ("audit_weekly_spot.py", "research_weekly_spot.py", "observe_weekly_spot.py",
                     "fetch_weekly_pilot.py"):
        require(digest(Path(__file__).with_name(filename).read_bytes()) == anchors[f"scripts/{filename}"],
                f"changed pilot source {filename}")
    known = {Path(k).name: v for k, v in anchors.items() if k.endswith(".zip.receipt.json")}
    require(len(known) == 170, "pre-pilot receipt count")
    summary = audit(root)
    require(all(case["passed"] for case in summary["summary"]["rules"].values()), "historical gate")
    result = audit_state(root / "forward", frozen["frozen-plan.json"], frozen["results.json"]["model"],
                         summary["summary"], summary["results_sha256"], anchors["scripts/observe_weekly_spot.py"],
                         known, datetime.now(UTC))
    result["historical_cases_reconciled"] = summary["cases_reconciled"]
    result["baseline_sha256"] = ANCHOR
    return result


if __name__ == "__main__":
    sys.addaudithook(offline_guard)
    print(json.dumps(inspect(ROOT), indent=2, allow_nan=False))
