"""Supplementary local verification, never a substitute for the original strict receipt.

The first trial sealed label counts but not a per-label availability receipt. A later read may
see additional labels dated earlier than the cutoff. Never change an issued forecast, threshold,
or receipt. Reject any reconstruction that does not match the complete sequence exactly.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import statistics

from scripts import spot_demo_feedback_report as evidence
from scripts import spot_shadow_data as ds, spot_shadow_score as original, spot_shadow_watch as watch
from scripts.spot_shadow_ledger import POLICIES, simulate

ROOT = ds.ROOT
LOCK = "45c9beaba5cc8c00367d4a8fae6824bd9347aafac7ff734262ac888f4331b549"
check = ds.check


def prefix(pool, count, cut, read):
    """A single deterministic prefix by writer timestamp. Never pick a subset by loss or price."""
    check(type(count) is int and 0 <= count <= len(pool) and cut < read, "impossible label count")
    check(
        len({row[0] for row in pool}) == len(pool) and all(type(at) is int and at < cut for _, _, at in pool),
        "untrusted labels",
    )
    rows = sorted(pool, key=lambda x: x[2])
    if count < len(rows):
        check(not count or rows[count - 1][2] < rows[count][2], "ambiguous transaction split")
        check(read - rows[count][2] <= 2000, "not a cutoff delay")
    return rows[:count], rows[count:]


def initial_lock(path):
    config = ROOT / "supplement-protocol.json"
    check(ds.digest(config) == LOCK, "changed diagnostic contract")
    rec = json.loads(config.read_bytes())
    check(
        ds.digest(ROOT / "evaluation-locked.json") == rec["original"]
        and ds.digest(ROOT / "observer-replay-first-failure.txt") == rec["exception"],
        "lost original evidence",
    )
    with path.open("rb") as f:
        for _ in range(rec["records"]):
            line = f.readline()
            check(line.endswith(b"\n"), "truncated incident evidence")
    check(hashlib.sha256(line[:-1]).hexdigest() == rec["chain"], "incident history changed")


def feedback_block(mentor, event, log):
    meta = {r["slot"]: r for r in event["updates"]}
    check(len(meta) == len(event["updates"]), "duplicate observation slot")

    def read(k, cut):
        check(k in meta and meta[k]["end"] == cut, "feedback clock mismatch")
        pool = [v for v in watch.matured(k, cut) if (k, v[0]) in mentor.past]
        taken, extra = prefix(pool, meta[k]["n"], cut, event["read"])
        log.append(
            dict(
                slot=k,
                cut=cut,
                read=event["read"],
                n=len(taken),
                afterward=len(pool),
                omitted=[dict(symbol=s, label_time=t, observed_delta=event["read"] - t) for s, _, t in extra],
                reconstructed_label_hash=hashlib.sha256(ds.encode(taken)).hexdigest(),
            )
        )
        return taken

    actual = mentor.settle(event["read"], read)
    check(
        ds.encode(actual) == ds.encode(event["updates"])
        and ds.encode(watch.mix(mentor.loss)) == ds.encode(event["weights"]),
        "reconstructed weights differ",
    )
    return actual


def reconcile(p, partial):
    path = ROOT / "predictions.jsonl"
    initial_lock(path)
    records, head = original.read_chain(path, partial=partial)
    start, end = p["future_from"], p["future_before"]
    h = records[0]
    check(
        h["folder"] == "reviewed"
        and h["primary"] == ds.digest(ROOT / "plan.json")
        and h["secondary"] == ds.digest(ROOT / "secondary.json")
        and h["code"] == ds.digest(watch.__file__)
        and h["model"]["sealed"] <= h["at"] < start,
        "changed trial inputs",
    )
    models, alpha, lock = watch.load_model(ROOT / "reviewed", p)
    check(lock == h["model"], "changed trial weights")
    cfg = watch.secondary(p)
    footer = records[-1] if records[-1]["type"] == "end" else None
    rolls = records[1:-1] if footer else records[1:]
    check(len(rolls) % 2 == 0, "unpaired forecast")
    history = ds.observations(start - 20 * ds.MINUTE, end)
    index = ds.index_rows(history, p["assets"])
    eligible = {k for k, v in index.items() if start <= v["time"] < end}
    mentor = watch.Mentor(p, cfg)
    found, skipped, updates, log = {}, set(), [], []
    prev = h["at"]
    for event, pub in zip(rolls[::2], rolls[1::2], strict=True):
        check(
            event["type"] == "forecast"
            and pub["type"] == "published"
            and start <= event["read"] < end
            and prev <= event["read"] <= event["at"] <= pub["at"],
            "receipt time",
        )
        prev = pub["at"]
        updates.extend(feedback_block(mentor, event, log))
        for s, k in event["skipped"]:
            key = s, k
            check(
                key in eligible
                and key not in found
                and key not in skipped
                and index[key]["time"] <= event["read"],
                "unexplained gap",
            )
            a = index[key]
            check(
                ds.context(index, s, k) is None or not a["trained"] or a["predicted"] is None,
                "usable input was skipped",
            )
            skipped.add(key)
        keys = [(v["symbol"], v["slot"]) for v in event["rows"]]
        rebuilt, absent = watch.observations(index, keys, models, alpha, cfg["shocks"], event["weights"])
        check(
            not absent and ds.encode(rebuilt) == ds.encode(event["rows"]), "different forecast / model inputs"
        )
        for key, r in zip(keys, rebuilt, strict=True):
            check(
                key in eligible
                and key not in found
                and key not in skipped
                and r["source_time"] <= event["read"]
                and pub["at"] < end
                and 0 <= pub["at"] - r["source_time"] <= 12000,
                "late or duplicated forecast",
            )
            found[key] = dict(**r, sealed_at=pub["at"])
            mentor.register(found[key])
    if footer:
        counts = footer["counts"]
        check(
            footer["learned"] == mentor.used
            and counts.get("issued", 0) == len(found)
            and counts.get("gaps", 0) == len(skipped)
            and footer["at"] >= prev,
            "observer counts changed",
        )
    check(any(v["omitted"] for v in log), "supplement not required")
    return found, dict(
        head=head,
        predictions=len(found),
        eligible=len(eligible),
        missing_context=len(skipped),
        unobserved=len(eligible - found.keys() - skipped),
        end=footer,
        updates=updates,
        end_weights=watch.mix(mentor.loss),
        rechecked=True,
        strict_replay=False,
        asof_inferred=True,
        feedback_checks=log,
        individual_times_proven=False,
        complete=bool(footer and footer["reason"] == "elapsed" and footer["at"] >= end),
    )


def price_diagnostics(rows, sources):
    """Compare price series and confidence without scoring one clock as another."""
    paired = []
    spreads = []
    for r in rows:
        source = sources[r["symbol"], r["slot"]]
        check(source["time"] == r["source_time"], "source changed")
        if source["status"] != "scored":
            continue
        ds.phase(source, source["at"] + 1, source["at"] + 1)
        check(
            source["at"] > r["sealed_at"] and source["future_event"] > r["sealed_at"],
            "unsealed public target",
        )
        paired.append((r, source))
        spreads.append(abs(r["demo_mid"] / source["mid"] - 1) * 10000)
    if not paired:
        return {"n": 0}
    diff = [abs(r["actual"] - s["actual"]) * 10000 for r, s in paired]
    nonflat = [(r, s) for r, s in paired if r["actual"] and s["actual"]]
    return dict(
        n=len(paired),
        both_moving=len(nonflat),
        sign_conflicts=sum(r["actual"] * s["actual"] < 0 for r, s in nonflat),
        lag_median_ms=statistics.median(r["seen"] - s["time"] for r, s in paired),
        initial_gap_median_bp=statistics.median(spreads),
        target_gap_mae_bp=statistics.fmean(diff),
        public_mae_bp={
            k: statistics.fmean(abs(r.get(k, 0) - s["actual"]) * 1e4 for r, s in paired) for k in POLICIES
        },
    )


def score(*, partial=False):
    p = ds.plan()
    try:
        original.replay(p, partial=partial)
    except ValueError as error:
        if str(error) != "future or missing update":
            raise
    else:
        raise ValueError("use the original verifier")
    found, proof = reconcile(p, partial)
    spec = p["source_capture"]
    path = ROOT.parent / "spot-demo-feedback-v1" / str(spec["begin"]) / "frames.jsonl"
    with path.open("rb") as f:
        check(ds.encode(json.loads(f.readline())["spec"]) == ds.encode(spec), "changed Demo study")
    study, issued, meta = evidence.audit(path, partial=partial)
    subset = {k: v for k, v in issued.items() if p["future_from"] <= v["source_time"] < p["future_before"]}
    common = original.pair(found, subset)
    labels = []
    for row in study.outcomes:
        key = row["symbol"], row["slot"]
        if key in common:
            r = common[key]
            check(r["sealed_at"] < row["exit_ts"] <= row["at"], "outcome before publication")
            labels.append(
                dict(
                    **r,
                    actual=row["actual"],
                    seen=row["seen"],
                    at=row["at"],
                    demo_mid=(row["quote"]["bid"] + row["quote"]["ask"]) / 2,
                )
            )
    check(len({(r["symbol"], r["slot"]) for r in labels}) == len(labels), "duplicate outcome")
    grouped = {
        k: [r for r in labels if k in r["shock"]["flags"]]
        for k in ("jump", "spread", "broad_selloff", "thin_context")
    }
    grouped["ordinary"] = [r for r in labels if not r["shock"]["flags"]]
    markets = simulate(common.values(), (f for f in original.frames(path) if f["seen"] <= meta["last"]), p)
    if not partial:
        check(ds.digest(path) == meta["sha256"], "capture modified")
    blocks = original.blocks(labels)
    source = {
        (r["sym"], r["slot"]): r for r in ds.observations(p["future_from"], p["future_before"], training=True)
    }
    quality = {k: original.metric(labels, k) for k in POLICIES}
    counts = Counter("down" if r["actual"] < 0 else "up" if r["actual"] > 0 else "flat" for r in labels)
    downs = [r for r in labels if r["actual"] < 0]
    ups = [r for r in labels if r["actual"] > 0]
    sides = {}
    for name in ("tcn", "raw", "adaptive"):
        sides[name] = dict(
            up=sum(r[name] > 0 for r in ups),
            down=sum(r[name] < 0 for r in downs),
            predicted_positive=sum(r[name] > 0 for r in labels),
            max_forecast_bp=max((r[name] * 1e4 for r in common.values()), default=None),
            balanced=(sum(r[name] > 0 for r in ups) / len(ups) + sum(r[name] < 0 for r in downs) / len(downs))
            / 2
            if ups and downs
            else None,
        )
    return dict(
        type="paper-only",
        eligibility="DO_NOT_PROMOTE",
        complete=False,
        observation_closed=proof["complete"] and meta["complete"],
        supplement=LOCK,
        reason="Strict availability replay failed. Count-based time-prefix reconstruction only.",
        primary=hval("plan.json"),
        secondary=hval("secondary.json"),
        model_lock=hval("reviewed/model.json"),
        audit=proof,
        capture=meta,
        quality=quality,
        auxiliary=original.diagnostic(labels),
        coverage=dict(
            demo_issued=len(subset),
            paired_issued=len(common),
            paired_scored=len(labels),
            distinct_symbols=len({v["symbol"] for v in labels}),
            unpriced_or_waiting=len(common) - len(labels),
            nonoverlapping_groups=len(blocks),
        ),
        regimes={k: {q: original.metric(rows, q) for q in POLICIES} for k, rows in grouped.items()},
        blocks=blocks,
        economics=markets,
        price_diagnostics=price_diagnostics(labels, source),
        sign_counts=dict(counts),
        direction=sides,
    )


def hval(name):
    return ds.digest(ROOT / name)


if __name__ == "__main__":
    result = score()
    print(ds.save(ROOT / "supplement.json", result))
