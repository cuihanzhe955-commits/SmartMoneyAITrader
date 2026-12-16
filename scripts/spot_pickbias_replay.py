"""Offline overlay on a completed trial. Verify every arm before attributing or filtering it."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np

from scripts import spot_conditional_eval as ev
from scripts import spot_model_store as store
from scripts import spot_pickbias_overlay as guard
from scripts import spot_stress_readout as audit
from scripts.spot_stress_finish import read

check = store.require
ARMS = ("spread", "choice", "factor", "conditional")
SHADOW = "residual_guard"


def records(fit, p, inventory, verified, group):
    root = fit.ROOT
    local = dict(
        p,
        assets=p["groups"][group],
        targets=[s for s in p["groups"][group] if s in p["targets"]],
    )
    reader = fit.archives.Panel(p, group, None, inventory)
    files = reader.inventory(local)
    blocks, history = [], []
    for kind, size in (("result", 2248), ("boundary", 208)):
        key = group + "-" + kind
        record = read(root / (key + ".json"), verified["groups"][group][kind])
        check(
            record["decisions"] == size
            and record["group"] == group
            and record["assets"] == local["assets"]
            and record["plan"] == store.digest(root / "protocol.json")
            and record["model"] == store.digest(root / "models/model.json")
            and record["archive"] == store.digest(root / "archives.json")
            and record["execution"] == "none"
            and record["promotion"] is False,
            "record identity mismatch",
        )
        log = (root / (key + "-tickets.jsonl")).read_bytes()
        forecasts = root / (key + "-forecasts.npz")
        check(
            store.sha(log) == record["tickets_sha"]
            and store.digest(forecasts) == record["forecast_sha"],
            "tampered ledger",
        )
        with np.load(forecasts, allow_pickle=False) as f:
            v = dict(f)
        t = v["timestamp"].reshape(-1, 8)[:, 0].copy()
        check(
            len(t) == size
            and np.array_equal(v["timestamp"], t.repeat(8))
            and (np.diff(t) > 0).all(),
            "clock drift",
        )
        path = np.full((size, 721, 8), np.nan)
        history.append(((t, path, v), (t, path)))
        blocks.append((record, [json.loads(row) for row in log.splitlines()]))
    for month in p["months"]:
        start = (
            int(datetime.strptime(month, "%Y-%m").replace(tzinfo=UTC).timestamp())
            * 1000
        )
        closes = reader.independent_closes(local, files, month)
        for (t, path, _), _ in history:
            offsets = (t - start) // 60000
            ok = (offsets >= 0) & (offsets + 720 < len(closes))
            path[ok] = closes[offsets[ok, None] + np.arange(721)]
    for (t, path, v), _ in history:
        truth = 1e4 * (path[:, -1] / path[:, 0] - 1)
        check(
            np.isfinite(path).all()
            and (path > 0).all()
            and np.allclose(truth.ravel(), v["swing_truth"], atol=1e-7, rtol=0),
            "incomplete or inconsistent return path",
        )
    yield "result", blocks[0], history[0][0], np.ones(len(history[0][0][0]), bool)
    full, _, mask = ev.cash.panel.merge_for_history(*history)
    yield "boundary", blocks[1], full, mask


def checked_rows(record, rows, t, mask, view, arm):
    selected = np.argwhere(view["flags"] & mask[:, None])
    totals = record["selection"][arm]
    check(len(selected) == totals["trades"], "signal count drift")
    orders = {}
    for level in audit.LEVELS:
        table = [x for x in rows if x["arm"] == arm and x["level"] == level]
        check(len(table) == len(selected), "trade count mismatch")
        for row, (i, k) in zip(table, selected, strict=True):
            check(
                (row["time"], row["index"], row["asset"])
                == (int(t[i]), int(k), record["assets"][k]),
                "wrong clock or coin",
            )
            if "predicted_bp" in row:
                audit.near(float(view["pred"][i, k]), row["predicted_bp"])
            if "risk_margin_bp" in row:
                audit.near(float(view["margin"][i, k]), row["risk_margin_bp"])
        orders[level] = table
    return orders


def investigate(record, rows, bundle, mask):
    t, paths, v = bundle
    y = v["swing_truth"].reshape(-1, 8)
    choices = ev.policy.selection(t, paths, v)
    views = {k: choices[k] for k in ("spread", "choice")}
    views["factor"] = ev.control.select(t, paths, v)
    source = record["primary"]
    check(source in ("conditional", "factor"), "unsupported control")
    if source == "conditional":
        views[source] = ev.select(t, paths, v)
    lookup_index = {int(a): i for i, a in enumerate(t)}
    assets = record["assets"]

    def lookup(coin, when):
        return paths[lookup_index[when], :, assets.index(coin)].tolist()

    books = {}
    for arm, view in views.items():
        orders = checked_rows(record, rows, t, mask, view, arm)
        books[arm] = audit.verify_pair(record["books"][arm], orders, lookup)
        if arm == source:
            reference = orders
    shadow = guard.filter_view(t, v, views[source])
    views[SHADOW] = shadow
    bias = guard.paired(y, views, mask, baseline="factor", candidate=source)
    for arm in books:
        report = record["selection"][arm]
        for field, key in (
            ("gross_forecast_bp", "expected_bp"),
            ("gross_actual_bp", "observed_bp"),
        ):
            x = bias["own_entries"][arm][key]
            if x is None:
                check(report[field] is None, "missing observation")
            else:
                audit.near(x, report[field])
    books[SHADOW], subset = guard.settlement(
        record["books"][source], reference, lookup, shadow, t, mask
    )
    for level, slip in ev.LEVELS.items():
        rec, _ = ev.cash.ledger.settle(
            t[mask],
            paths[mask],
            shadow["flags"][mask],
            slip,
            np.full_like(t[mask], 720),
        )
        for key in ("tickets", "net", "gross", "fee", "slip", "wins", "drawdown_pct"):
            audit.near(rec[key], books[SHADOW][level][key])
    activity = mask & views[source]["flags"].any(1)
    trace = [
        {
            "time": int(t[i]),
            "count": int(shadow["counts"][i]),
            "remaining_bias_bp": float(shadow["debits"][i]),
            "kept": bool(shadow["flags"][i].any()),
        }
        for i in np.flatnonzero(activity)
    ]
    return {
        "books": books,
        "bias": bias,
        "source": source,
        "trace": trace,
        "shadow_tickets": subset,
    }


def check_prior():
    """Frozen controls only, not a score of the new forecaster."""
    fit = ev.fit.repaired
    p = read(fit.ROOT / "protocol.json")
    proof = read(fit.ROOT / "verified.json")
    inv = fit.archives.inventory(p)
    for group in ("A", "B"):
        for kind, (rec, rows), block, mask in records(fit, p, inv, proof, group):
            r = investigate(rec, rows, block, mask)
            print(
                group,
                kind,
                "reproduced legacy books",
                list(r["books"])[:-1],
                "old signals",
                len(r["trace"]),
                flush=True,
            )
