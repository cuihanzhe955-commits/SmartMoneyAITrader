"""Paired price-only secondary trial. Does not use reconstructed learner updates to score the fixed models."""

from __future__ import annotations

import json
from collections import Counter

from scripts import spot_shadow_data as ds, spot_shadow_gpu_pilot as pilot
from scripts import spot_shadow_score as sc, spot_shadow_watch as original
from scripts import spot_demo_feedback_report as demo
from scripts.spot_shadow_ledger import simulate

check = ds.check


def replay(q, p, partial):
    nets, alpha, digest = pilot.weights(q)
    entries, head = sc.read_chain(pilot.ROOT / "sealed.jsonl", partial=partial)
    lock = entries[0]
    start, end = q["sample_from"], q["before"]
    check(
        lock["at"] < start
        and lock["at"] >= q["at"]
        and lock["plan"] == pilot.LOCK
        and lock["model"] == digest
        and lock["script"] == ds.digest(pilot.__file__),
        "updated pilot",
    )
    rows = ds.observations(start - 64 * ds.MINUTE, end)
    index = ds.index_rows(rows, p["assets"])
    eligible = {k for k, r in index.items() if start <= r["time"] < end}
    tail = entries[-1] if entries[-1]["type"] == "end" else None
    sections = entries[1:-1] if tail else entries[1:]
    visited = set()
    current = {}
    skip = Counter()
    last = lock["at"]
    for saved, published in zip(sections[::2], sections[1::2], strict=True):
        check(
            saved["type"] == "forecast"
            and published["type"] == "published"
            and last <= saved["read"]
            and start <= saved["read"] < end
            and saved["read"] <= saved["at"] <= published["at"],
            "receipt order",
        )
        last = published["at"]
        keys = [(r["symbol"], r["slot"]) for r in saved["rows"]]
        for k in keys:
            check(
                k in eligible and k not in visited and 0 <= saved["read"] - index[k]["time"] <= 12000,
                "stale, duplicate or foreign pilot input",
            )
            visited.add(k)
        rebuilt = pilot.forecast(index, keys, nets, alpha)
        check(ds.encode(rebuilt) == ds.encode(saved["rows"]), "GPU snapshot mismatch")
        for k, r in zip(keys, rebuilt, strict=True):
            if r.get("skipped"):
                skip["missing_lookback"] += 1
            elif last >= end or last - r["source_time"] > 12000:
                skip["late"] += 1
            else:
                current[k] = dict(**r, sealed_at=last)
    if tail:
        check(
            tail["seen"] == len(visited) and tail["predictions"] == len(current) and tail["at"] >= last,
            "incorrect pilot tally",
        )
        log = (ds.ROOT / "logs/pilot2.log").read_text("utf8").splitlines()
        check(any(line.endswith(head) for line in log), "missing pilot receipt")
    complete = bool(tail and tail["reason"] == "elapsed" and tail["at"] >= end)
    return (
        current,
        index,
        dict(
            lock=lock,
            head=head,
            eligible=len(eligible),
            observed=len(visited),
            unseen=len(eligible - visited),
            predictions=len(current),
            skips=dict(skip),
            complete=complete,
            tail=tail,
        ),
    )


def fixed_reference(p, index, subset, partial):
    """Only recheck the frozen TCN and source forecasts in the overlap. No adaptive result is compared."""
    records, head = sc.read_chain(ds.ROOT / "predictions.jsonl", partial=partial)
    header = records[0]
    members, alpha, lock = original.load_model(ds.ROOT / "reviewed", p)
    check(
        header["primary"] == ds.digest(ds.ROOT / "plan.json")
        and header["model"] == lock
        and header["at"] < p["future_from"]
        and header["code"] == ds.digest(original.__file__),
        "reference changed",
    )
    if not partial:
        check(
            any(r.endswith(head) for r in (ds.ROOT / "logs/watch.log").read_text("utf8").splitlines()),
            "TCN receipt",
        )
    cfg = original.secondary(p)
    groups = records[1:-1] if records[-1]["type"] == "end" else records[1:]
    out = {}
    for event, pub in zip(groups[::2], groups[1::2], strict=True):
        check(event["type"] == "forecast" and pub["type"] == "published", "unsealed reference")
        nonadaptive = [r for r in event["rows"] if (r["symbol"], r["slot"]) in subset]
        if not nonadaptive:
            continue
        keys = [(r["symbol"], r["slot"]) for r in nonadaptive]
        # Prediction values are unaffected by the mixing weights. Replay all rows in the batch so
        # floating-point reduction and dimensions match the original CPU path.
        batch = [(r["symbol"], r["slot"]) for r in event["rows"]]
        recreated, _ = original.observations(index, batch, members, alpha, cfg["shocks"], event["weights"])
        check(ds.encode(recreated) == ds.encode(event["rows"]), "reference prediction mismatch")
        for key, row in zip(keys, nonadaptive, strict=True):
            check(
                key not in out
                and row["source_time"] <= event["read"] <= event["at"] <= pub["at"] < p["future_before"]
                and pub["at"] - row["source_time"] <= 12000,
                "reference clock",
            )
            out[key] = dict(**row, sealed_at=pub["at"])
    return out


def paired_records(first, new, issued):
    primary = sc.pair(first, issued)
    merged = {}
    for k, a in primary.items():
        r = new[k]
        check(
            (r["source_time"], r["event"], r["trained"], r["raw"])
            == (a["source_time"], a["source_event"], a["trained"], a["raw"]),
            "different underlying input",
        )
        # One common readiness timestamp and one fresh price rule for all three fixed models.
        merged[k] = dict(a, ready=max(a["ready"], r["sealed_at"]), second=r["estimate"])
    return merged


def compare(rows, frames, p):
    """Reuse the frozen TCN position slot to apply exactly the same, ungated long-only conditions."""
    first = simulate(rows, iter(frames), p)
    second = simulate((dict(r, tcn=r["second"]) for r in rows), iter(frames), p)
    check(
        first["coverage"] == second["coverage"]
        and first["ledgers"]["raw"] == second["ledgers"]["raw"]
        and first["average_hurdle_bp"] == second["average_hurdle_bp"],
        "mismatched costs",
    )
    return dict(
        coverage=first["coverage"],
        average_hurdle_bp=first["average_hurdle_bp"],
        ledgers={
            "raw": first["ledgers"]["raw"],
            "tcn": first["ledgers"]["tcn"],
            "second": second["ledgers"]["tcn"],
        },
    )


def metrics(labels):
    out = {k: sc.metric(labels, k) for k in ["flat", "tcn", "raw"]}
    out["second"] = sc.metric([dict(r, tcn=r["second"]) for r in labels], "tcn")
    for k in ("raw", "tcn", "second"):
        up = [r for r in labels if r["actual"] > 0]
        down = [r for r in labels if r["actual"] < 0]
        out[k]["balanced"] = (
            0.5 * (sum(r[k] > 0 for r in up) / len(up) + sum(r[k] < 0 for r in down) / len(down))
            if up and down
            else None
        )
    return out


def score(*, partial=False):
    q, p = pilot.spec()
    active, index, audit = replay(q, p, partial)
    reference = fixed_reference(p, index, active, partial)
    path = ds.ROOT.parent / "spot-demo-feedback-v1" / str(p["source_capture"]["begin"]) / "frames.jsonl"
    with path.open("rb") as fd:
        check(
            ds.encode(json.loads(fd.readline())["spec"]) == ds.encode(p["source_capture"]),
            "different observer",
        )
    study, issued, meta = demo.audit(path, partial=partial)
    matches = paired_records(reference, active, issued)
    labels = []
    for r in study.outcomes:
        k = r["symbol"], r["slot"]
        if k in matches:
            source = matches[k]
            check(source["ready"] < r["exit_ts"] <= r["at"], "unsealed outcome")
            labels.append(dict(**source, actual=r["actual"], at=r["at"], seen=r["seen"]))
    check(len({(r["symbol"], r["slot"]) for r in labels}) == len(labels), "repeated label")
    panel = [f for f in sc.frames(path) if q["sample_from"] <= f["seen"] <= meta["last"]]
    ledgers = compare(list(matches.values()), panel, p)
    if not partial:
        check(meta["sha256"] == ds.digest(path), "changed receipts")
    p_assets = set(p["pretrain_assets"])
    n = sum(r["actual"] > 0 for r in labels)
    neg = sum(r["actual"] < 0 for r in labels)
    return dict(
        type="prospective-paper-only",
        authority="never",
        complete=audit["complete"] and meta["complete"],
        eligibility="DO_NOT_PROMOTE",
        audit=audit,
        capture=meta["sha256"],
        paired=len(matches),
        n=len(labels),
        prices=ledgers,
        score=metrics(labels),
        up=n,
        down=neg,
        nonoverlapping=len(sc.blocks(labels)),
        forecasts_max={
            k: max((r[k] * 1e4 for r in matches.values()), default=None) for k in ["raw", "tcn", "second"]
        },
        in_domain=metrics([r for r in labels if r["symbol"] in p_assets]),
        other_assets=metrics([r for r in labels if r["symbol"] not in p_assets]),
    )


if __name__ == "__main__":
    report = score()
    print(ds.save(pilot.ROOT / "report.json", report))
