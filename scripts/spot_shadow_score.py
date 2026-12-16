"""Independently replay the challenger, then compare it on the incumbent's sealed Demo frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics

from scripts import spot_demo_feedback_report as feedback
from scripts import spot_shadow_data as ds, spot_shadow_watch as watch
from scripts.spot_shadow_ledger import POLICIES, estimates, simulate

ROOT = ds.ROOT
check = ds.check


def read_chain(path, *, partial=False):
    previous = ""
    stamp = 0
    records = []
    with path.open("rb") as f:
        for line in f:
            if partial and not line.endswith(b"\n"):
                break
            check(len(line) < 100000 and line.endswith(b"\n"), "torn forecast")
            item = json.loads(line)
            check(item["previous"] == previous and ds.encode(item) == line[:-1], "forecast chain changed")
            previous = hashlib.sha256(line[:-1]).hexdigest()
            record = item["record"]
            check(type(record["at"]) is int and stamp <= record["at"], "clock reversed")
            stamp = record["at"]
            records.append(record)
    check(records and records[0]["type"] == "lock", "missing lock")
    if partial and records[-1]["type"] == "forecast":
        records.pop()
    check(partial or records[-1]["type"] == "end", "incomplete observer")
    return records, previous


def replay(p, *, partial=False):
    cfg = watch.secondary(p)
    records, head = read_chain(ROOT / "predictions.jsonl", partial=partial)
    header = records[0]
    start, stop = p["future_from"], p["future_before"]
    check(
        header["primary"] == ds.digest(ROOT / "plan.json")
        and header["secondary"] == ds.digest(ROOT / "secondary.json")
        and header["code"] == ds.digest(watch.__file__)
        and header["model"]["sealed"] <= header["at"] < start
        and header["folder"] == "reviewed",
        "wrong challenger protocol",
    )
    members, alpha, lock = watch.load_model(ROOT / header["folder"], p)
    check(lock == header["model"], "challenger was changed")
    data = ds.observations(start - 20 * ds.MINUTE, stop)
    index = ds.index_rows(data, p["assets"])
    eligible = {k for k, r in index.items() if start <= r["time"] < stop}
    footer = records[-1] if records[-1]["type"] == "end" else None
    pairs = records[1:-1] if footer else records[1:]
    check(len(pairs) % 2 == 0, "missing publication receipt")
    mentor = watch.Mentor(p, cfg)
    found, updates, gaps = {}, [], set()
    last = header["at"]
    for event, pub in zip(pairs[::2], pairs[1::2], strict=True):
        check(event["type"] == "forecast" and pub["type"] == "published", "invalid sequence")
        now = event["read"]
        check(start <= now < stop and last <= now <= event["at"] <= pub["at"], "invalid observation time")
        last = pub["at"]
        changes = mentor.settle(now, watch.matured)
        w = watch.mix(mentor.loss)
        check(changes == event["updates"] and w == event["weights"], "future or missing update")
        updates.extend(changes)
        keys = [(x["symbol"], x["slot"]) for x in event["rows"]]
        predicted, _ = watch.observations(index, keys, members, alpha, cfg["shocks"], w)
        check(ds.encode(predicted) == ds.encode(event["rows"]), "prediction not reproducible")
        for s, k in event["skipped"]:
            check((s, k) not in gaps and (s, k) not in found and (s, k) in eligible, "bad exclusion")
            a = index[s, k]
            check(
                ds.context(index, s, k) is None or not a["trained"] or a["predicted"] is None,
                "eligible context excluded",
            )
            gaps.add((s, k))
        for k, r in zip(keys, predicted, strict=True):
            check(
                k in eligible
                and k not in gaps
                and k not in found
                and r["source_time"] <= now
                and r["source_time"] + 12000 >= pub["at"] < stop,
                "late or duplicated",
            )
            item = dict(**r, sealed_at=pub["at"])
            mentor.register(item)
            found[k] = item
    if footer:
        check(
            footer["learned"] == mentor.used
            and footer["counts"].get("issued", 0) == len(found)
            and footer["counts"].get("gaps", 0) == len(gaps),
            "counts changed",
        )
    summary = dict(
        head=head,
        predictions=len(found),
        eligible=len(eligible),
        missing_context=len(gaps),
        unobserved=len(eligible - set(found) - gaps),
        end=footer,
        updates=updates,
        end_weights=watch.mix(mentor.loss),
        rechecked=True,
        complete=bool(footer and footer["reason"] == "elapsed" and footer["at"] >= stop),
    )
    return found, summary


def frames(path):
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            r = json.loads(line)
            if "frame" in r:
                yield r["frame"]


def pair(found, issued):
    rows = {}
    for k in sorted(set(issued) & set(found)):
        a, b = found[k], issued[k]
        check(
            (a["source_time"], a["source_event"], a["trained"], a["raw"])
            == (b["source_time"], b["source_event"], b["source_n"], b["raw"]),
            "different source",
        )
        rows[k] = dict(**a, calibrated=b["calibrated"], fee=b["fee"], ready=max(a["sealed_at"], b["seen"]))
    return rows


def metric(rows, name):
    if not rows:
        return {"n": 0}
    y = [r["actual"] for r in rows]
    v = [estimates(r)[name] for r in rows]
    e = [(prediction - truth) * 1e4 for prediction, truth in zip(v, y)]
    hits = sum(a * b > 0 for a, b in zip(y, v))
    moving = sum(a != 0 for a in y)
    signals = sum(bool(a) and bool(b) for a, b in zip(y, v))
    declines = sum(a < 0 for a in y)
    return dict(
        n=len(y),
        mae_bp=statistics.fmean(map(abs, e)),
        rmse_bp=math.sqrt(statistics.fmean(x * x for x in e)),
        moving=moving,
        issued_direction=signals,
        correct=hits,
        correct_per_moving=hits / moving if moving else None,
        conditional_hit=hits / signals if signals else None,
        declines=declines,
        declines_detected=sum(a < 0 and b < 0 for a, b in zip(y, v)),
        mae_down_bp=statistics.fmean(abs(x) for x, a in zip(e, y) if a < 0) if declines else None,
    )


def blocks(rows):
    # Greedy time blocks use all simultaneous forecasts only if starts do not overlap the prior exit.
    result, limit = [], 0
    by_slot = {}
    for r in rows:
        by_slot.setdefault(r["slot"], []).append(r)
    for k, group in sorted(by_slot.items()):
        if min(r["seen"] for r in group) <= limit:
            continue
        limit = max(r["at"] for r in group)
        result.append(
            dict(slot=k, n=len(group), ends=limit, mae_bp={q: metric(group, q)["mae_bp"] for q in POLICIES})
        )
    return result


def diagnostic(rows):
    if not rows:
        return {"n": 0}
    moving = [r for r in rows if r["actual"] != 0]
    return dict(
        n=len(rows),
        n_moving=len(moving),
        direction_head_correct=sum((r["p_up"] - 0.5) * r["actual"] > 0 for r in moving),
        direction_brier=statistics.fmean((r["p_up"] - float(r["actual"] > 0)) ** 2 for r in moving)
        if moving
        else None,
        negatives=sum(r["actual"] < 0 for r in moving),
        down_mae_bp=statistics.fmean(abs(r["down_bp"] - max(0, -r["actual"] * 1e4)) for r in rows),
        zero_down_mae_bp=statistics.fmean(max(0, -r["actual"] * 1e4) for r in rows),
        tail_brier=statistics.fmean((r["p_tail"] - float(r["actual"] > 0.005)) ** 2 for r in rows),
        actual_over_50bp=sum(r["actual"] > 0.005 for r in rows),
    )


def score(*, partial=False):
    p = ds.plan()
    found, proof = replay(p, partial=partial)
    spec = p["source_capture"]
    path = ROOT.parent / "spot-demo-feedback-v1" / str(spec["begin"]) / "frames.jsonl"
    with path.open("rb") as f:
        check(ds.encode(json.loads(f.readline())["spec"]) == ds.encode(spec), "changed book feed")
    study, issued, meta = feedback.audit(path, partial=partial)
    subset = {k: v for k, v in issued.items() if p["future_from"] <= v["source_time"] < p["future_before"]}
    common = pair(found, subset)
    scored = []
    for out in study.outcomes:
        k = out["symbol"], out["slot"]
        if k in common:
            check(common[k]["sealed_at"] < out["exit_ts"] <= out["at"], "post-outcome forecast")
            scored.append(dict(**common[k], actual=out["actual"], seen=out["seen"], at=out["at"]))
    groups = {
        flag: [r for r in scored if flag in r["shock"]["flags"]]
        for flag in ("jump", "spread", "broad_selloff", "thin_context")
    }
    groups["ordinary"] = [r for r in scored if not r["shock"]["flags"]]
    economic = simulate(common.values(), (r for r in frames(path) if r["seen"] <= meta["last"]), p)
    if not partial:
        check(ds.digest(path) == meta["sha256"], "capture changed during audit")
    windows = blocks(scored)
    return dict(
        type="paper-only",
        eligibility="DO_NOT_PROMOTE",
        complete=proof["complete"] and meta["complete"],
        reason="One intraday observation cannot satisfy the registered multi-day gate.",
        model_lock=ds.digest(ROOT / "reviewed" / "model.json"),
        primary=ds.digest(ROOT / "plan.json"),
        secondary=ds.digest(ROOT / "secondary.json"),
        audit=proof,
        capture=meta,
        coverage=dict(
            demo_issued=len(subset),
            paired_issued=len(common),
            paired_scored=len(scored),
            distinct_symbols=len({r["symbol"] for r in scored}),
            unpriced_or_waiting=len(common) - len(scored),
            nonoverlapping_groups=len(windows),
        ),
        quality={q: metric(scored, q) for q in POLICIES},
        auxiliary=diagnostic(scored),
        regimes={k: {q: metric(group, q) for q in POLICIES} for k, group in groups.items()},
        blocks=windows,
        economics=economic,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = score(partial=args.partial)
    if args.save:
        name = f"checkpoint-{ds.ms()}.json" if args.partial else "result.json"
        ds.save(ROOT / name, result)
    print(ds.encode(result).decode())
