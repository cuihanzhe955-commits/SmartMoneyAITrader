"""Run the new accounting on saved forecasts with Conditional substituted for FocusNet. Never a score."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_focuscheck_eval as ev
from scripts import spot_model_store as store
from scripts.spot_model_store import require as check


def replay(root, group):
    p = ev.fit.read(root / "protocol.json")
    assets = p["groups"][group]
    local = dict(p, assets=assets, targets=[s for s in assets if s in p["targets"]])
    archive = ev.fit.repaired.archives
    reader = archive.Panel(p, group, lambda *args: None, archive.inventory(p))
    files = reader.inventory(local)
    expected, data = {}, []
    reviews = ev.cash.old.Reviews(local, None, None, None)
    for kind in ("result", "boundary"):
        name = f"{group}-{kind}"
        old = json.loads((root / (name + ".json")).read_bytes())
        expected[kind] = old
        with np.load(root / (name + "-forecasts.npz"), allow_pickle=False) as raw:
            v = dict(raw)
        t = v["timestamp"].reshape(-1, 8)[:, 0].copy()
        with np.load(root / (name + "-reviews.npz"), allow_pickle=False) as raw:
            check(np.array_equal(t, raw["entry_decision_ms"]), "stored review clocks")
            h = raw["members"]
            for i, z in enumerate(t):
                reviews.by_time[int(z)] = h[:, i].copy()
        for k in (*ev.policy.FIELDS, "market_up"):
            v[ev.PREFIX + k] = v[ev.prior.PREFIX + k].copy()
        paths = np.full((len(t), 721, 8), np.nan)
        data.append(((t, paths, v), (t, paths)))
    for month in p["months"]:
        start = int(
            datetime.strptime(month, "%Y-%m").replace(tzinfo=UTC).timestamp() * 1000
        )
        closes = reader.independent_closes(local, files, month)
        for (t, paths, _), _ref in data:
            ix = (t - start) // 60000
            valid = (ix >= 0) & (ix + 720 < len(closes))
            paths[valid] = closes[ix[valid, None] + np.arange(721)]
    check(all(np.isfinite(z[0][1]).all() for z in data), "incomplete trade path")
    outputs = ev.combined(local, *data, reviews)
    for kind, (result, rows, *_others) in zip(
        ("result", "boundary"), outputs, strict=True
    ):
        old = expected[kind]
        for k, book in old["books"].items():
            check(
                all(result["books"][k][l] == book[l] for l in ev.LEVELS),
                "baseline accounting changed: " + k,
            )
        check(
            result["books"]["conditional"] == result["books"]["focusnet"],
            "stand-in differs",
        )
        overlay = ev.fit.read(Path("artifacts/dec16-pickbias-v1/evidence.json"))[
            group + "-" + kind
        ]["books"]["residual_guard"]
        check(overlay["excluded"] == result["guard_excluded"], "guard blocked totals")
        for level in ev.LEVELS:
            book = result["books"]["residual_guard"][level]
            for k in ("tickets", "gross", "fee", "slip", "net", "drawdown_pct", "wins"):
                ev.audit.near(book[k], overlay[level][k])
        original = [z for z in rows if z["arm"] not in ("focusnet", "residual_guard")]
        check(
            store.sha(ev.cash.old.previous.prior.old.old.journal_bytes(original))
            == old["tickets_sha"],
            "trade ledger drift",
        )
        print(
            group,
            kind,
            len(old["books"]),
            "frozen controls equal",
            len(original),
            "ticket rows",
            "substitution only, not fresh performance",
            flush=True,
        )


def run():
    for group in ("A", "B"):
        replay(Path("artifacts/dec16-conditional-v1"), group)
