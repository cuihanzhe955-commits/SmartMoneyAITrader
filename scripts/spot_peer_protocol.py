"""Freeze the new peer cohort before downloading prices or fitting a model."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_anchor_fit as prior
from scripts import spot_anchor_policy as decision
from scripts import spot_model_store as store

ROOT = Path("artifacts/dec15-peer-v1")
ASSETS = [
    "ARBUSDT",
    "OPUSDT",
    "BTCUSDT",
    "STXUSDT",
    "ETHUSDT",
    "ARUSDT",
    "IMXUSDT",
    "ENSUSDT",
]
check = store.require


def diagnosis(root):
    read = prior.d.read
    result = read(root / "result.json")
    meta = read(root / "verified.json")
    check(
        meta["reconciled"]
        and not meta["promotion"]
        and meta["result"] == store.digest(root / "result.json"),
        "need the verified reference",
    )
    for k in ("feedback", "challengers"):
        check(
            result[k + "_sha"] == store.digest(root / (k + ".jsonl")),
            "reference changed",
        )
    check(
        store.digest(root / "forecasts.npz") == result["forecasts"],
        "forecast receipt changed",
    )
    with np.load(root / "forecasts.npz", allow_pickle=False) as f:
        v = dict(f)

    def journal(k):
        return [
            json.loads(t)
            for t in (root / (k + ".jsonl")).read_text("utf8").splitlines()
        ]

    clock = v["timestamp"][::8]
    discount = np.array([t["discount_bp"] for t in journal("feedback")])
    pred = v["anchor_pred"] - discount.repeat(8)
    _, _, margin, chosen, safe = decision.select(v, pred, clock)
    counts = (safe & (margin > 0)).reshape(-1, 8).sum(1)[chosen.any(1)]
    tickets = [
        t
        for t in journal("challengers")
        if t["arm"] == "adaptive" and t["level"] == "base"
    ]
    base = result["challengers"]["adaptive"]["books"]["base"]
    book = base["book"]
    check(
        [t["time"] for t in tickets] == clock[chosen.any(1)].tolist()
        and len(tickets) == book["tickets"]
        and abs(sum(t["net"] for t in tickets) - book["net"]) < 1e-8,
        "reference tickets out of sync",
    )
    return {
        "scope": "diagnostic only, never a new test",
        "parent": store.digest(root / "result.json"),
        "eligible_options": counts.tolist(),
        "actionable": int((counts > 1).sum()),
        "best_week_tickets": [
            {**{k: t[k] for k in ("asset", "time", "net")}, "choices": int(n)}
            for t, n in zip(tickets, counts, strict=True)
            if t["week"] == book["best_week"]
        ],
        "week": book["best_week"],
        "net": book["net"],
        "excluding": book["without_best_week"],
        "matched_index": base["basket"]["net"],
    }


def freeze():
    root = prior.ROOT
    p, _ = prior.validated()
    check(not ROOT.exists(), "a new, empty cohort is required")
    diag = diagnosis(root)
    check(
        diag["actionable"] == 12
        and all(r["choices"] == 1 for r in diag["best_week_tickets"]),
        "study premise no longer holds",
    )
    store.publish_file(ROOT / "diagnosis.json", data=store.encode(diag))
    files = [
        "protocol.json",
        "models/model.json",
        "research-receipt.json",
        "verified.json",
        "forecasts.npz",
        "challengers.jsonl",
        "feedback.jsonl",
        "result.json",
        "REPORT.md",
        "sealed.json",
    ]
    p.update(
        parent=prior.d.read(root / "research-receipt.json")["receipt"],
        parent_hashes={path: store.digest(root / path) for path in files},
        frozen=datetime.now(UTC).isoformat(),
        diagnosis=store.digest(ROOT / "diagnosis.json"),
        assets=ASSETS,
        targets=[ASSETS[i] for i in decision.TARGETS],
        seeds=[31101, 31107, 31113],
        batch=2048,
        epochs=7,
        save_every=52,
        primary="peer",
        challengers=["static", "adaptive", "peer"],
        question="Does a learned within-time relative rank improve selection versus adaptive margin at identical entry times?",
        independent=(
            "Six new target symbols absent from local study controls, archive filenames and protocol search. "
            "Fixed before fetching. Calendar, BTC and ETH overlap earlier panels. Cross-asset holdout only."
        ),
        model=(
            "Three new GPU rankers, frozen prior encoder initialization only. Smooth L1 on 250bp-scale relative 12h "
            "returns, plus pairwise logistic loss; one equal vote per date group, exclude BTC/ETH from targets. "
            "Select minimum objective on 2025 Q1, audit on Apr-Sep 2025; no tuning on the held-out six."
        ),
        policy=(
            "Keep the frozen adaptive 12h execution clock, costs, masks and positive risk-adjusted expected edge. "
            "Rerank approved symbols only by mean learned relative score; stable tie favors the original. "
            "Unchanged ticket amount and duration. Matched basket is a diagnostic benchmark only."
        ),
        gates=p["gates"]
        + (
            " Apply original gates to peer, same cash, timing and sample thresholds. Additionally "
            "require at least 30 multi-option entries and 12 active decision weeks, at least one "
            "changed choice and strictly positive improvement vs adaptive both overall and after "
            "removing the strongest incremental week under both cost scenarios. No deployment."
        ),
        missing="Require every predeclared UTC minute and matching ZIP checksum; no filling or replacement.",
    )
    store.publish_file(ROOT / "protocol.json", data=store.encode(p))
    print(store.digest(ROOT / "protocol.json"), diag["actionable"], diag["week"])


if __name__ == "__main__":
    freeze()
