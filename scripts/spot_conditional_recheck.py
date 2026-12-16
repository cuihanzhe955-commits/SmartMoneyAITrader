"""Run the new accounting on saved forecasts with Factor substituted for Conditional. Never a score."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_conditional_eval as ev
from scripts import spot_model_store as store
from scripts.spot_model_store import require as check


def replay(root, group):
    p, _ = ev.fit.repaired.validated()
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
        for k in ev.policy.FIELDS:
            v[ev.PREFIX + k] = v[ev.control.PREFIX + k].copy()
        v[ev.PREFIX + "market_up"] = np.full(len(t) * 8, 0.5)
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
            check(result["books"][k] == book, "baseline accounting changed: " + k)
        check(
            result["books"]["factor"] == result["books"]["conditional"],
            "stand-in differs",
        )
        original = [z for z in rows if z["arm"] != "conditional"]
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
        replay(Path("artifacts/dec16-factor-v1"), group)
