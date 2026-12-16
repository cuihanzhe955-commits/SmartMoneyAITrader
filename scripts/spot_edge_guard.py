"""Frozen veto-only follow-up. No refit, new risk thresholds or network calls."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from scripts import spot_edge_archives as first
from scripts import spot_edge_data as data
from scripts import spot_edge_eval as score
from scripts import spot_edge_guard_archive as archive
from scripts import spot_edge_train as train
from scripts import spot_flow_archives as fa
from scripts import spot_model_backup as bk
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_netprofit_data as ds

check = store.require
ROOT = archive.ROOT
OUT = ROOT / "holdout"


def veto(v):
    old, price, edge = (v[k + "_flag"] for k in ("old", "price", "edge"))
    check(
        all(a.shape == old.shape and a.dtype == bool for a in (old, price, edge))
        and not (price & ~old).any()
        and not ((old | edge) & ~v["eligible"]).any(),
        "inconsistent universe",
    )
    for k in ("edge", "price"):
        flag = v[k + "_flag"]
        check(
            np.all((v[k + "_win"][flag] > 0.5) & (v[k + "_stress"][flag] > v[k + "_buffer"][flag])),
            "unsupported decision",
        )
    selected = old & (price | edge)
    check(np.all(v["old_net"][selected] > 0), "uncovered base costs")
    for k in ("pred", "net", "sd", "up", "loss"):
        v["guard_" + k] = v["old_" + k]
    v["guard_flag"] = selected


def blocks(p, inventory):
    base = first.plan()
    candidate = train.load_model(base)
    parents = train.members(base)
    bundle, coef = data.d.frozen(fa.plan())
    tables = {row["url"]: row for row in inventory["files"]}

    def read(s, m, rate=False):
        url = fa.funding(s, m) if rate else ds.archive.archive_url(s, m)
        path = archive.path_for(url)
        fa.verify(path, tables[url])
        with zipfile.ZipFile(path) as z:
            items = z.infolist()
            check(
                len(items) == 1
                and items[0].filename == path.stem + ".csv"
                and items[0].file_size <= 18_000_000,
                "invalid archive",
            )
            with z.open(items[0]) as stream:
                if rate:
                    check(
                        stream.readline().strip() == b"calc_time,funding_interval_hours,last_funding_rate",
                        "funding header",
                    )
                rows = np.loadtxt(stream, delimiter=",", comments=None)
        return data.funding(rows, m) if rate else data.candle(rows, m)

    prev = np.column_stack([read(s, p["context_warmup"][0])[0][-8 * 1440 :] for s in fa.RATES])
    for m in p["holdout"]:
        ds.yield_for_desk()
        rows = [read(s, m) for s in p["assets"]]
        bars = np.column_stack([r[0] for r in rows])
        tape = np.stack([r[1] for r in rows], axis=1)
        rates = tuple(read(s, m, True) for s in fa.RATES)
        pair = bars[:, [2, 4]]
        hours, h0 = data.context(np.vstack([prev, pair]), m)
        prev = pair[-8 * 1440 :].copy()
        t, stamps, v, x, scale, stats = data.features(bars, tape, rates, hours, h0, m, bundle, coef)
        data.decide(v, x, scale, parents, candidate, base["arms"])
        veto(v)
        paths = data.realize(bars, t, stamps, v)
        stats.update(funding_rows=[len(r) for r in rates], eligible_rows=int(v["eligible"].sum()))
        yield m, (stamps, paths, v, tuple(p["arms"])), stats


def verdict(monthly, total, coverage):
    def map_arms(r):
        return {"edge" if k == "guard" else "independent" if k == "edge" else k: v for k, v in r.items()}

    grade = score.assess({m: map_arms(r) for m, r in monthly.items()}, map_arms(total), coverage)
    for level in score.LEVELS:
        new = total["guard"]["costs"][level]["net_per_ticket"]
        old = total["old"]["costs"][level]["net_per_ticket"]
        if new is None or new <= max(0, old or 0):
            grade["failures"].append(level + ":per_ticket")
    grade["passed"] = not grade["failures"]
    return grade


def compare(batch, summary):
    stamps, paths, v, _ = batch
    keep = v["guard_flag"]
    reject = v["old_flag"] & ~keep
    check(not np.any(keep & ~v["old_flag"]), "invented opportunity")
    groups = score.entries(stamps, paths, reject.reshape(-1, 8))
    excluded = {level: score.books.ledger(groups, "signal", level) for level in score.LEVELS}
    score.audit.verify(stamps, paths, reject.reshape(-1, 8), excluded)
    for level in score.LEVELS:
        for field in ["tickets", "gross", "net", "fee", "slip"]:
            x, y = (summary[k]["books"]["signal"][level][field] or 0 for k in ("old", "guard"))
            check(abs(x - y - (excluded[level][field] or 0)) < 1e-7, "elimination mismatch")
    return excluded


def run():
    p = archive.plan()
    inputs = archive.verify()
    check(
        p["antecedent"] == release.locate("edge-evaluation", score.origin(first.plan())),
        "wrong control version",
    )
    lock = {
        "design": archive.LOCK,
        "code": store.digest(__file__),
        "loader": store.digest(archive.__file__),
        "archives": store.digest(ROOT / "archives.json"),
        "parent": p["antecedent"],
    }
    with store.exclusive(ROOT / "score.lock"):
        store.publish_file(OUT / "before.json", data=store.encode(lock))
        months = {}
        coverage = {}
        batches = {}
        for m, b, stats in blocks(p, inputs):
            batches[m] = b
            months[m] = score.analyze(b, p["assets"])
            coverage[m] = stats
            print(m, stats["available"], stats["grid"], flush=True)
        check(list(batches) == p["holdout"], "missing windows")
        pooled = score.ev.pool(list(batches.values()))
        total = score.analyze(pooled, p["assets"])
        score.fe.reconcile(months, total, p["arms"])
        dropped = compare(pooled, total)
        decision = verdict(months, total, coverage)
        journal = b"".join(
            store.encode(t) + b"\n" for k in p["arms"] for t in score.tickets(pooled, p["assets"], k)
        )
        store.publish_file(OUT / "tickets.jsonl", data=journal)
        dig = train.publish_npz(OUT / "forecasts.npz", pooled[2])
        result = {
            "input": lock,
            "coverage": coverage,
            "monthly": months,
            "total": total,
            "verdict": decision,
            "tickets": store.sha(journal),
            "forecasts": dig,
            "rejected": dropped,
            "cash": 0,
            "execution": "offline",
        }
        store.publish_file(OUT / "result.json", data=store.encode(result))
        files = {}
        for f in [
            ROOT / "protocol.json",
            ROOT / "archives.json",
            Path(__file__).resolve().relative_to(Path.cwd()),
            Path("scripts/spot_edge_guard_archive.py"),
            *(OUT / k for k in ("before.json", "result.json", "tickets.jsonl", "forecasts.npz")),
        ]:
            bk.put(files, f)
        for u in first.sources(p)[0]:
            f = archive.path_for(u).relative_to(Path.cwd())
            bk.put(files, f)
            bk.put(files, f.with_suffix(".zip.CHECKSUM"))
        release.extend(
            p["antecedent"], "edge-filter", files, "edge-evaluation", result=store.digest(OUT / "result.json")
        )
        for k, r in total.items():
            b = r["books"]["signal"]["base"]
            print(k, b["tickets"], b["net"], b["drawdown_pct"], b["without_best_week"])
        print("verdict", decision)


if __name__ == "__main__":
    run()
