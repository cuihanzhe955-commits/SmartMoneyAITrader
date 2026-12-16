"""Independent read-back of the locked four-hour experiment. No model selection or venue calls."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_horizon_data as source

ROOT = source.ROOT / "six"
FROZEN = "a60ac2d0174bf24f7d743e723106e6f858f255de301bfbdcf90f565323ba3261"
PUBLISHED = "d2a81f762eaf1452079db37a1b7964c6569cec0c83c6fea52e940223ce755ee4"


def strict(path, digest):
    data = path.read_bytes()
    ds.check(sha256(data).hexdigest() == digest, "unrecognized result")
    return json.loads(data)


def close(actual, wanted):
    ds.check(
        math.isclose(actual, wanted, rel_tol=1e-10, abs_tol=1e-8), "settlement mismatch"
    )


def mark(path, multiple):
    """Unit all-in ticket at base; same quantity under stress. Use relative prices, not fitter functions."""
    ds.check(
        path.shape == (241,) and np.isfinite(path).all() and (path > 0).all(),
        "missing minute",
    )
    ds.check(multiple in (1, 2), "unknown spread stress")
    slip = 0.0015 * multiple
    unit = 25 / (1.001 * 1.0015)
    mid = path / path[0] * unit
    proceeds = mid * (1 - slip)
    entry = unit * (1 + slip)
    paid = entry * 1.001
    liquidation = proceeds * 0.999 - paid
    return liquidation, dict(
        gross=float(mid[-1] - unit),
        slippage=float(slip * (unit + mid[-1])),
        fees=float((entry + proceeds[-1]) / 1000),
        spent=paid,
        net=float(liquidation[-1]),
    )


def worst(curves):
    cash = peak = 400.0
    drawdown = 0.0
    historical = []
    for path in curves:
        for delta in path:
            equity = cash + float(delta)
            peak = max(peak, equity)
            drawdown = max(drawdown, 100 * (peak - equity) / peak)
        cash += float(path[-1])
        historical.append(cash - 400)
    return dict(cash=cash, worst_pct=drawdown, cumulative=historical)


def reconcile(plan, vectors, receipts, official, prices):
    rows = []
    paths = dict(base=[], stress=[])
    slots = []
    previous = None
    assets = plan["assets"]
    for month in plan["holdout"]:
        bars = prices(month, plan)
        n = len(assets)
        ds.check(
            len(set(assets)) == n == 8 and bars.shape[1] == n, "incorrect universe"
        )
        start = datetime.fromisoformat(month + "-01T00:00:00+00:00")
        t = np.arange(959, len(bars) - 241, 240)
        series = {
            k: vectors[month + "_" + k]
            for k in ("minute", "flag", "target", "pred", "sd", "up")
        }
        ds.check(
            all(v.shape == (n * len(t),) for v in series.values()), "missing panel rows"
        )
        ds.check(
            np.array_equal(np.repeat(t, n), series["minute"]), "misaligned minutes"
        )
        realized = (bars[t + 241, :] / bars[t + 1, :] - 1) * 10000
        ds.check(np.array_equal(series["target"], realized.ravel()), "target mismatch")
        hurdle = (1.001 * 1.0015 / (0.999 * 0.9985) - 1) * 10000
        recalculated = (series["pred"] - series["sd"] > hurdle) & (series["up"] > 0.5)
        ds.check(np.array_equal(recalculated, series["flag"]), "selection changed")
        for block, index in enumerate(t.tolist()):
            chosen = np.flatnonzero(recalculated[block * n : (block + 1) * n]).tolist()
            if not chosen:
                continue
            ds.check(len(slots) < len(receipts), "missing ledger row")
            record = receipts[len(slots)]
            at = start + timedelta(minutes=index + 2)
            end = at + timedelta(hours=4)
            year, week, _ = at.isocalendar()
            ds.check(
                record["when"] == at.isoformat()
                and record["end"] == end.isoformat()
                and record["month"] == month
                and record["tick"] == index
                and record["week"] == f"{year}-W{week:02d}"
                and record["k"] == len(chosen)
                and record["symbols"] == [assets[j] for j in chosen]
                and (previous is None or previous <= at),
                "ticket identity mismatch",
            )
            previous = end
            slots.append(record["when"])
            group_start = len(rows)
            for level, multiplier in (("base", 1), ("stress", 2)):
                values = []
                marks = []
                for offset, j in enumerate(chosen):
                    curve, parts = mark(bars[index + 1 : index + 242, j], multiplier)
                    values.append(parts)
                    marks.append(curve)
                    if level == "base":
                        r = block * n + j
                        rows.append(
                            dict(
                                when=record["when"],
                                asset=assets[j],
                                estimate_bp=float(series["pred"][r]),
                                outcome_bp=float(series["target"][r]),
                                **parts,
                            )
                        )
                    else:
                        rows[group_start + offset]["stress_net"] = parts["net"]
                paths[level].append(np.sum(marks, axis=0))
                expected = record["books"]["signal"][level]
                for key in ("spent", "net", "fees", "slippage", "gross"):
                    close(sum(item[key] for item in values), expected[key])
    ds.check(len(receipts) == len(slots) and rows, "missing or repeated signals")
    drawdowns = {}
    for level, curves in paths.items():
        summary = worst(curves)
        original = official["pooled"]["books"]["signal"][level]
        close(summary["cash"], original["cash"])
        close(summary["worst_pct"], original["drawdown_pct"])
        ds.check(len(rows) == original["tickets"], "missing tickets")
        drawdowns[level] = summary
    return rows, slots, drawdowns


def describe(rows):
    ds.check(bool(rows), "no selected signals")
    grouped = {}
    for row in rows:
        grouped.setdefault(row["when"], []).append(row)
    by_time = {t: sum(x["net"] for x in group) for t, group in grouped.items()}
    assets = {}
    for sym in sorted({r["asset"] for r in rows}):
        items = [r for r in rows if r["asset"] == sym]
        assets[sym] = dict(
            n=len(items),
            gross=sum(r["gross"] for r in items),
            net=sum(r["net"] for r in items),
            wins=sum(r["net"] > 0 for r in items),
        )
    net = sum(by_time.values())
    return dict(
        n=len(rows),
        moments=len(grouped),
        predicted_bp=sum(r["estimate_bp"] for r in rows) / len(rows),
        realized_bp=sum(r["outcome_bp"] for r in rows) / len(rows),
        gross_positive=sum(r["gross"] > 0 for r in rows),
        after_cost_positive=sum(r["net"] > 0 for r in rows),
        net=net,
        stress_net=sum(r["stress_net"] for r in rows),
        assets=assets,
        max_group=max(map(len, grouped.values())),
        positive_groups=sum(v > 0 for v in by_time.values()),
        without_best_moment=net - max(by_time.values()),
        without_worst_moment=net - min(by_time.values()),
        worst_moment=min(by_time, key=by_time.get),
        best_moment=max(by_time, key=by_time.get),
    )


def audit():
    frozen = strict(ROOT / "report.json", FROZEN)
    receipts = strict(ROOT / "hypothetical.json", frozen["ledger_sha256"])
    ds.check(ds.digest(ROOT / "model.json") == frozen["model"], "unmatched model")
    with np.load(ROOT / "price_vectors.npz", allow_pickle=False) as packed:
        vectors = {k: packed[k] for k in packed.files}
    digest = sha256()
    for key, value in sorted(vectors.items()):
        digest.update(key.encode() + np.ascontiguousarray(value).tobytes())
    ds.check(digest.hexdigest() == frozen["forecast_sha256"], "unverified vectors")
    rows, slots, curves = reconcile(
        source.plan(), vectors, receipts, frozen, source.prices
    )
    return dict(
        scope="offline_price_sensitivity_only",
        frozen=FROZEN,
        observations=rows,
        moments=slots,
        paths=curves,
        attribution=describe(rows),
        source=ds.digest(__file__),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("score", "recheck"))
    out = ROOT / "attribution.json"
    report = audit()
    if cli.parse_args().action == "score":
        print(ds.save(out, report))
    else:
        ds.check(ds.encode(report) == out.read_bytes(), "accounting changed")
        print(ds.digest(out))
