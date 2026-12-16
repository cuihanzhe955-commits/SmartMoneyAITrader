"""Independent spot-only historical evaluation. No account, service, or promotion interface."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_consensus_metrics as cm
from scripts import spot_edge_archives as a
from scripts import spot_edge_data as data
from scripts import spot_edge_model as model
from scripts import spot_edge_train as train
from scripts import spot_flow_eval as fe
from scripts import spot_model_backup as bk
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_netprofit_verify as audit
from scripts import spot_shadow_horizon_score as books

check = store.require
ROOT = a.ROOT
OUT = ROOT / "holdout"
LEVELS = {"base": tr.SLIP, "stress": 2 * tr.SLIP}
MINUTE = 60000


def entries(stamps, paths, mask):
    eligible = model.investible(8)
    check(
        mask.dtype == bool and mask.shape == (len(stamps), 8) and not mask[:, ~eligible].any(),
        "invalid tickets",
    )
    ledger = []
    for j in np.flatnonzero(mask.any(axis=1)):
        start = int(stamps[j]) + MINUTE
        when = datetime.fromtimestamp(start / 1000, UTC)
        year, week, _ = when.isocalendar()
        count = int(mask[j].sum())
        rng = np.random.default_rng(int(stamps[j]))
        allocations = {
            "signal": mask[j].astype(float),
            "basket": eligible * count / 6,
            "shuffle": np.zeros(8),
        }
        allocations["shuffle"][eligible] = rng.permutation(mask[j][eligible])
        ledgers = {}
        for mode, v in allocations.items():
            check(abs(float(v.sum()) - count) < 1e-8 and not v[~eligible].any(), "mismatched exposure")
            ledgers[mode] = {k: books.reprice(paths[j], books.TICKET * v, slip) for k, slip in LEVELS.items()}
        ledger.append(
            {
                "when": when.isoformat(),
                "end": datetime.fromtimestamp((start + 240 * MINUTE) / 1000, UTC).isoformat(),
                "week": f"{year}-W{week:02d}",
                "k": count,
                "ledgers": ledgers,
            }
        )
    return ledger


def tickets(batch, assets, arm):
    stamps, paths, v, _ = batch
    flags = v[arm + "_flag"].reshape(-1, 8)
    for j, k in zip(*np.nonzero(flags), strict=True):
        i = 8 * j + k
        entry, exit_ = float(paths[j, 0, k]), float(paths[j, -1, k])
        cashflows = {
            level: books.reprice(paths[j, :, k, None], np.array([books.TICKET]), slip)[1]
            for level, slip in LEVELS.items()
        }
        yield {
            "time": int(stamps[j]),
            "entry_ms": int(stamps[j]) + MINUTE,
            "exit_ms": int(stamps[j]) + 241 * MINUTE,
            "asset": assets[k],
            "arm": arm,
            "entry": entry,
            "exit": exit_,
            "cashflows": cashflows,
            "predicted_bp": float(v[arm + "_pred"][i]),
            "predicted_net_bp": float(v[arm + "_net"][i]),
            "realized_bp": float(v["truth"][i]),
        }


def analyze(batch, assets):
    stamps, paths, v, arms = batch
    eligible = model.investible(len(stamps) * 8)
    check(
        len(assets) == len(set(assets)) == 8 and [assets[i] for i in (2, 4)] == ["BTCUSDT", "ETHUSDT"],
        "asset mapping",
    )
    check(
        np.array_equal(v["timestamp"], stamps.repeat(8)) and np.array_equal(v["eligible"], eligible),
        "row alignment",
    )
    result = {}
    for arm in arms:
        mask = v[arm + "_flag"]
        check(
            np.array_equal(v[arm + "_net"], tr.after_cost(v[arm + "_pred"], tr.SLIP))
            and (v[arm + "_net"][mask] > 0).all(),
            "nonpositive predicted margin",
        )
        matrix = mask.reshape(-1, 8)
        journal = entries(stamps, paths, matrix)
        stats = books.report(
            {
                "target": v["truth"][eligible],
                "actual_drop": v["drop"][eligible],
                "pred": v[arm + "_pred"][eligible],
                "sd": v[arm + "_sd"][eligible],
                "flag": mask[eligible],
                "loss": v[arm + "_loss"][eligible],
            },
            journal,
        )
        book = stats["books"]["signal"]
        stats["audit"] = audit.verify(stamps, paths, matrix, book)
        stats["costs"] = cm.metrics(stamps, paths, matrix, book)
        stats["estimates"] = {}
        for key, scope in (("common", v["old_flag"]), ("all", eligible), ("chosen", mask)):
            q = data.d.re.estimate(v["truth"], v[arm + "_pred"], scope)
            if q["n"]:
                q["risk_brier"] = float(np.mean((v[arm + "_loss"][scope] - v["drop"][scope]) ** 2))
                q["direction_brier"] = float(np.mean((v[arm + "_up"][scope] - (v["truth"][scope] > 0)) ** 2))
            stats["estimates"][key] = q
        rows = list(tickets(batch, assets, arm))
        stats["by_symbol"] = dict(Counter(row["asset"] for row in rows))
        stats["winners"] = sum(r["cashflows"]["base"]["net"] > 0 for r in rows)
        for level, slip in LEVELS.items():
            pred = tr.after_cost(v["truth"][mask], slip).sum() * books.TICKET / 1e4
            recorded = sum(x["cashflows"][level]["net"] for x in rows)
            check(
                abs(pred - recorded) < 1e-7 and abs(recorded - (book[level]["net"] or 0)) < 1e-7,
                "ticket reconciliation",
            )
        result[arm] = stats
    return result


def assess(monthly, total, coverage):
    check(bool(monthly) and set(monthly) == set(coverage), "missing coverage")
    reasons = list(books.gate({m: r["edge"] for m, r in monthly.items()}, total["edge"])["failures"])
    for m, r in monthly.items():
        if coverage[m]["coverage"] < 0.8:
            reasons.append(m + ":coverage")
        for level in LEVELS:
            dd = r["edge"]["books"]["signal"][level]["drawdown_pct"]
            if dd is None or dd > 2:
                reasons.append(m + ":" + level + ":drawdown")
    for level in LEVELS:
        x = total["edge"]["books"]["signal"][level]
        for arm, r in total.items():
            if arm != "edge" and (x["net"] or 0) <= max(0, r["books"]["signal"][level]["net"] or 0):
                reasons.append(level + ":compare:" + arm)
        rest = total["edge"]["costs"][level]["without_best_week"]
        if not rest or (rest["net"] or 0) <= 0:
            reasons.append(level + ":without_best_week")
    return {
        "passed": not reasons,
        "failures": reasons,
        "profit_verified": False,
        "live": False,
        "promotion": False,
    }


def origin(p):
    src = release.locate("edge-source", p["history"])
    return release.locate("edge-weights", src)


def run():
    p = a.plan()
    parent = origin(p)
    archive = a.verified()
    plan = {
        "model": store.digest(train.OUT / "model.json"),
        "protocol": a.LOCK,
        "archives": store.digest(ROOT / "archives.json"),
        "weights": parent,
        "evaluator": store.digest(__file__),
        "data": store.digest(data.__file__),
    }
    with store.exclusive(ROOT / "evaluator.lock"):
        store.publish_file(OUT / "before.json", data=store.encode(plan))
        batches, coverage, monthly = {}, {}, {}
        for m, batch, stats in data.blocks(p, archive):
            batches[m] = batch
            coverage[m] = stats
            monthly[m] = analyze(batch, p["assets"])
            print(m, "checked", stats["available"], stats["grid"], flush=True)
        check(list(batches) == p["holdout"], "missing month")
        combined = ev.pool(list(batches.values()))
        total = analyze(combined, p["assets"])
        fe.reconcile(monthly, total, p["arms"])
        verdict = assess(monthly, total, coverage)
        journal = b"".join(
            store.encode(row) + b"\n" for arm in p["arms"] for row in tickets(combined, p["assets"], arm)
        )
        store.publish_file(OUT / "tickets.jsonl", data=journal)
        pred = train.publish_npz(OUT / "forecasts.npz", combined[2])
        result = {
            "input": plan,
            "coverage": coverage,
            "monthly": monthly,
            "total": total,
            "verdict": verdict,
            "tickets": store.sha(journal),
            "forecasts": pred,
            "cash": 0,
            "execution": "offline",
        }
        store.publish_file(OUT / "result.json", data=store.encode(result))
        files = {}
        for path in [
            Path(__file__).resolve().relative_to(Path.cwd()),
            Path("scripts/spot_edge_data.py"),
            ROOT / "archives.json",
            *(OUT / k for k in ["before.json", "tickets.jsonl", "forecasts.npz", "result.json"]),
        ]:
            bk.put(files, path)
        for url in a.sources(p)[0]:
            f = a.file_for(url)
            bk.put(files, f)
            bk.put(files, f.with_suffix(".zip.CHECKSUM"))
        release.extend(
            parent, "edge-evaluation", files, "edge-weights", result=store.digest(OUT / "result.json")
        )
        print("audit", verdict)
        for k, r in total.items():
            b = r["books"]["signal"]["base"]
            print(k, b["tickets"], b["net"], b["drawdown_pct"], b["without_best_week"])


if __name__ == "__main__":
    run()
