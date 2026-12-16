"""Read a frozen quote experiment, audit the ledger and print non-identifying statistics.

No market downloads, exchange sessions, account permissions or trading writes.
"""

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from contextlib import closing

from scripts import spot_demo_feedback as fb
from scripts.spot_demo_feedback_capture import OUT, manifest, readonly
from scripts.spot_demo_feedback_receipts import execution_evidence
from scripts.spot_demo_market import BASE, SYMBOLS


def check(condition, label):
    if not condition:
        raise ValueError(label)


def encoded(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True)


def audit(path, *, partial=False):
    """Compare every sealed forecast, not just an aggregate at the end."""
    study = fb.Study()
    digest = hashlib.sha256()
    issued = {}
    close = None
    frames = 0
    gaps = Counter()
    observed = set()
    checks = set()
    latency = []
    time_limit = 0
    start = None
    with path.open("rb") as handle:
        for number, line in enumerate(handle):
            if partial and not line.endswith(b"\n"):
                break
            check(
                close is None and len(line) < 256_000 and line.endswith(b"\n"), "incomplete or extra record"
            )
            digest.update(line)
            entry = json.loads(line)
            if not number:
                spec = entry["spec"]
                start = spec["begin"]
                time_limit = spec["cutoff"]
                minutes = (time_limit - start) // fb.INTERVAL
                check(
                    1 <= minutes <= 360 and encoded(spec) == encoded(manifest(start, minutes)),
                    "source or fixed protocol differs; use the archived matching observer",
                )
                continue
            if "gap" in entry:
                check(
                    set(entry) == {"gap", "at"}
                    and type(entry["at"]) is int
                    and isinstance(entry["gap"], str)
                    and entry["gap"].isidentifier(),
                    "bad gap",
                )
                gaps[entry["gap"]] += 1
                continue
            if "end" in entry:
                check(set(entry) == {"end"} and isinstance(entry["end"], dict), "bad end")
                close = entry["end"]
                continue
            check(set(entry) == {"frame", "issued"}, "unknown record")
            d = entry["frame"]
            request = d["requested"]
            seen = d["seen"]
            check(start <= request <= seen <= time_limit + fb.HORIZON + fb.GRACE + 60_000, "window")
            check(seen < time_limit or not d["forecasts"], "prediction after cutoff")
            check(
                type(d["last_check"]) is int and -1000 <= request - d["last_check"] <= 91000,
                "no recent verified account sync",
            )
            checks.add(d["last_check"])
            check(all(s in SYMBOLS and fb.valid_quote(q, seen) for s, q in d["books"].items()), "bad quote")
            observed.update(d["books"])
            expected = study.step(d)
            check(encoded(expected) == encoded(entry["issued"]), "frozen forecast mismatch")
            for item in expected:
                key = (item["symbol"], item["slot"])
                check(key not in issued, "duplicate source")
                issued[key] = item
            frames += 1
            latency.append(seen - request)
    check(start is not None and frames, "no scored input frames")
    check(partial or close is not None, "still recording; explicitly request a partial audit")
    if close is not None:
        check(
            close["counts"]["frames"] == frames
            and close["pending"] == len(study.pending)
            and close["learning"] == dict(study.counts),
            "end counts mismatch",
        )
        check(
            {k: v for k, v in close["counts"].items() if k not in {"frames", "panel_skipped"}} == dict(gaps),
            "gap count mismatch",
        )
        if close["stopped"] is None:
            check(study.stamp >= time_limit and not study.pending, "incomplete capture")
    check(
        len(issued)
        == len(study.outcomes) + len(study.pending) + study.counts["missed"] + study.counts["fee_changed"],
        "unaccounted prediction",
    )
    timeline_check(study.outcomes)
    return (
        study,
        issued,
        {
            "sha256": digest.hexdigest(),
            "complete": bool(close and close["stopped"] is None and study.outcomes),
            "ended": close is not None,
            "begin": start,
            "last": study.stamp,
            "cutoff": time_limit,
            "accounts_checked_at_distinct_times": len(checks),
            "frames": frames,
            "missing_frames": sum(gaps.values()),
            "books_seen": len(observed),
            "median_request_ms": statistics.median(latency),
            "longest_request_ms": max(latency),
        },
    )


def timeline_check(rows):
    last_training = {}
    last_events = set()
    training_times = []
    for r in rows:
        key = r["symbol"]
        q = r["quote"]
        check(
            r["source_event"] <= r["source_time"] <= q["ts"] <= r["seen"]
            and r["seen"] + fb.HORIZON <= r["exit_ts"] <= r["at"] <= r["seen"] + fb.HORIZON + fb.GRACE,
            "bad forecast or label timeline",
        )
        check((key, r["exit_ts"]) not in last_events, "duplicate label")
        last_events.add((key, r["exit_ts"]))
        if r["train"]:
            check(r["seen"] > last_training.get(key, 0), "overlapping training labels")
            last_training[key] = r["at"]
            training_times.append(r["at"])
        # Independently reprice the cash legs, allowing only tiny floating-point drift.
        if r["net"] is not None:
            units = fb.NOTIONAL / (q["ask"] * (1 + r["fee"]) * (1 + fb.SLIPPAGE))
            cash = units * r["exit_bid"] * (1 - r["fee"]) * (1 - fb.SLIPPAGE)
            check(abs(cash - fb.NOTIONAL * (1 + r["net"])) < 1e-10, "quote round-trip mismatch")
    for r in rows:
        n = r["trained"]
        check(
            0 <= n <= len(training_times) and (not n or training_times[n - 1] < r["seen"]),
            "calibration used a future label",
        )


def source_match(root, frames, issued):
    """Offline check of immutable source columns only. Future labels never enter this query."""
    start = frames["begin"]
    end = min(frames["last"], frames["cutoff"] - 1)
    with closing(readonly(root / "public-5m.sqlite3")) as db:
        rows = db.execute(
            """
            SELECT sym,slot,time,event,trained,predicted FROM obs
            WHERE time BETWEEN ? AND ? AND predicted IS NOT NULL AND trained>0
            """,
            (start - fb.ENTRY_LAG, end),
        ).fetchall()
    sources = {(r["sym"], r["slot"]): r for r in rows if r["sym"] in SYMBOLS}
    for key, item in issued.items():
        r = sources.get(key)
        check(
            r is not None
            and (r["time"], r["event"], r["trained"], r["predicted"])
            == (item["source_time"], item["source_event"], item["source_n"], item["raw"]),
            "source prediction changed",
        )
    eligible = {key for key, r in sources.items() if r["time"] >= start}
    return {
        "non_cold_in_window": len(eligible),
        "matched_within_window": len(eligible.intersection(issued)),
        "carried_in_under_15s": len(issued.keys() - eligible),
        "missing_entry": len(eligible - issued.keys()),
    }


def avg(values):
    return statistics.fmean(values) if values else None


def basis(values):
    value = avg(values)
    return None if value is None else round(10_000 * value, 6)


def quality(rows):
    result = {}
    for key in ("raw", "calibrated", "flat"):
        residual = [r.get(key, 0) - r["actual"] for r in rows]
        negative = [r for r in rows if r["actual"] < 0]
        turning = [r for r in rows if r["actual"] and r.get(key, 0)]
        signals = [r for r in rows if r["liquid"] and r.get(key, 0) > r["hurdle"]]
        priced = [r for r in signals if r["net"] is not None]
        result[key] = {
            "mae_bp": basis([abs(e) for e in residual]),
            "bias_bp": basis(residual),
            "mae_on_declines_bp": basis([abs(r.get(key, 0) - r["actual"]) for r in negative]),
            "detected_declines": sum(r.get(key, 0) < 0 for r in negative),
            "correct_direction": sum(r.get(key, 0) * r["actual"] > 0 for r in turning),
            "direction_n": len(turning),
            "predicted_flat": sum(r.get(key, 0) == 0 for r in rows),
            "signal_n": len(signals),
            "priced_signals": len(priced),
            "signals_profitable": sum(r["net"] > 0 for r in priced),
            "mean_signal_quote_bp": basis([r["net"] for r in priced]),
            "mean_stress_quote_bp": basis([r["stress"] for r in priced]),
        }
    all_priced = [r for r in rows if r["net"] is not None]
    return {
        "n": len(rows),
        "n_symbols": len({r["symbol"] for r in rows}),
        "source_slots": len({r["slot"] for r in rows}),
        "declines": sum(r["actual"] < 0 for r in rows),
        "executable_depth_n": len(all_priced),
        "positive_quote_n": sum(r["net"] > 0 for r in all_priced),
        "positive_stress_n": sum(r["stress"] > 0 for r in all_priced),
        "all_quote_mean_bp": basis([r["net"] for r in all_priced]),
        "mean_hurdle_bp": basis([r["hurdle"] for r in rows if r["liquid"]]),
        "models": result,
    }


def grouped(rows, start):
    blocks = defaultdict(list)
    for r in rows:
        blocks[(r["seen"] - start) // fb.HORIZON].append(r)

    # Removing one time block always removes that same period from all models.
    def margin(key):
        return avg([abs(r["actual"]) - abs(r["calibrated"] - r["actual"]) for r in blocks[key]])

    best = max(blocks, key=margin) if len(blocks) > 1 else None
    alternate = [r for k, group in blocks.items() if k != best for r in group]
    delta = [margin(k) for k in blocks]
    return {
        "blocks": len(blocks),
        "better_than_flat": sum(d > 0 for d in delta),
        "worse_than_flat": sum(d < 0 for d in delta),
        "ties": sum(d == 0 for d in delta),
        "best_block_start": start + fb.HORIZON * best if best is not None else None,
        "mae_ex_best_against_flat_bp": {
            key: basis([abs(r.get(key, 0) - r["actual"]) for r in alternate]) if best is not None else None
            for key in ("raw", "calibrated", "flat")
        },
    }


def report(path, *, root=BASE, partial=False):
    study, issued, meta = audit(path, partial=partial)
    rows = study.outcomes
    mid = (meta["cutoff"] + meta["begin"]) // 2
    source = source_match(root, meta, issued)
    fills = execution_evidence(root, meta["begin"], meta["last"])
    return {
        "study": fb.VERSION,
        "data": "official_demo_quotes_only",
        "capture": meta,
        "source": source,
        "receipts_independent_of_quotes": fills,
        "counts": dict(study.counts),
        "unscored_at_end": len(study.pending),
        "gain_next": study.scale,
        "all": quality(rows),
        "non_overlapping_by_symbol": quality([r for r in rows if r["train"]]),
        "first_half": quality([r for r in rows if r["seen"] < mid]),
        "second_half": quality([r for r in rows if r["seen"] >= mid]),
        "blocks_5m": grouped(rows, meta["begin"]),
        "outcome_age_ms": [
            min((r["at"] - r["seen"] for r in rows), default=None),
            max((r["at"] - r["seen"] for r in rows), default=None),
        ],
        "trading_promotion": False,
        "strategy_pnl_from_quotes": None,
    }


def main():
    parser = argparse.ArgumentParser(description="复核本机 Demo 观察证据，只输出匿名统计")
    parser.add_argument("begin", type=int)
    parser.add_argument("--partial", action="store_true", help="允许核对进行中的观察，不作为完成记录")
    args = parser.parse_args()
    path = OUT / str(args.begin) / "frames.jsonl"
    check(
        path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(OUT.resolve()),
        "missing evidence",
    )
    summary = report(path, partial=args.partial)
    check(summary["capture"]["begin"] == args.begin, "study folder mismatch")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if args.partial or summary["capture"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
