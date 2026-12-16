"""Register the market and cost study before any held-out prices are read."""

import json
from datetime import UTC, datetime

import numpy as np

from scripts import spot_anchor_policy as decision
from scripts import spot_model_store as store
from scripts import spot_peer_fit as prior
from scripts import spot_tide_archives as archives
from scripts import spot_tide_funnel as funnel

ROOT = archives.ROOT
check = store.require
DAYS = [f"2026-12-{n:02d}" for n in range(11, 16)]


def diagnosis(root):
    r = prior.d.read(root / "result.json")
    proof = prior.d.read(root / "verified.json")
    check(
        proof["reconciled"]
        and not proof["live"]
        and proof["result"] == store.digest(root / "result.json"),
        "unverified comparison",
    )
    for key in ("peer", "feedback"):
        check(
            store.digest(root / (key + ".jsonl")) == r[key + "_sha"],
            "prior ledger changed",
        )
    check(
        store.digest(root / "forecasts.npz") == r["forecasts"], "forecast hash mismatch"
    )
    with np.load(root / "forecasts.npz", allow_pickle=False) as f:
        v = dict(f)

    def journal(key):
        return [
            json.loads(line)
            for line in (root / (key + ".jsonl")).read_text("utf8").splitlines()
        ]

    t = v["timestamp"][::8]
    history = journal("feedback")
    check([i["time"] for i in history] == t.tolist(), "shifted feedback")
    d = np.array([i["discount_bp"] for i in history])
    result = funnel.summarize(v, t, d)
    pred = v["anchor_pred"] - d.repeat(8)
    _, net, margin, chosen, safe = decision.select(v, pred, t)
    tickets = [row for row in journal("peer") if row["level"] == "base"]
    check([i["time"] for i in tickets] == t[chosen.any(1)].tolist(), "clock mismatch")
    stats = r["challengers"]["peer"]
    b = stats["books"]["base"]["book"]
    check(
        len(tickets) == b["tickets"]
        and abs(sum(t["net"] for t in tickets) - b["net"]) < 1e-8,
        "old ledger drift",
    )
    result.update(
        parent=proof["result"],
        study="dec15-peer-v1",
        purpose="explanation only, no tuning or reuse for scoring",
        counts_overlap=True,
        debit_mean_bp=float(d.mean()),
        cost_bps=float(funnel.BREAK_EVEN),
        peer_book={
            k: b[k]
            for k in (
                "gross",
                "fee",
                "slip",
                "net",
                "without_best_week",
                "drawdown_pct",
            )
        },
    )
    slices = {}
    for key, mask in (
        ("safe_below_cost", safe & (net <= 0)),
        ("safe_low_reserve", safe & (net > 0) & (margin <= 0)),
        ("vetoed", v["eligible"] & (margin > 0) & ~safe),
        ("qualified", safe & (margin > 0)),
    ):
        slices[key] = {
            "n": int(mask.sum()),
            "gross_mean_bp": float(v["swing_truth"][mask].mean()),
            "predicted_bp": float(pred[mask].mean()),
        }
    result["diagnostic_groups"] = slices
    return result


def freeze():
    p, _ = prior.validated()
    parent = prior.ROOT
    result = diagnosis(parent)
    check(
        [
            result["steps"][k]["rows"]
            for k in ("eligible", "up", "cost", "reserve", "safe", "pick", "traded")
        ]
        == [13488, 7098, 849, 289, 25, 8, 8],
        "unexpected prior population",
    )
    check(not ROOT.exists(), "experiment folder already present")
    store.publish_file(ROOT / "diagnosis.json", data=store.encode(result))
    required = (
        "protocol.json",
        "result.json",
        "verified.json",
        "research-receipt.json",
        "forecasts.npz",
        "peer.jsonl",
        "feedback.jsonl",
        "models/model.json",
        "sealed.json",
        "REPORT.md",
    )
    p.update(
        parent=prior.d.read(parent / "research-receipt.json")["receipt"],
        parent_hashes={k: store.digest(parent / k) for k in required},
        frozen=datetime.now(UTC).isoformat(),
        diagnosis=store.digest(ROOT / "diagnosis.json"),
        assets=list(archives.ASSETS),
        targets=list(archives.TARGETS),
        days=DAYS,
        seeds=[32101, 32107, 32113],
        batch=3072,
        epochs=8,
        save_every=35,
        primary="tide",
        challengers=["static", "adaptive", "peer", "direction", "tide"],
        question="Can conditional net payoffs improve basket direction and safe opportunity recall while covering two-sided costs?",
        independent=(
            "Six target symbols absent from the preflight name and research inventory. "
            "The monthly panel shares dates and BTC/ETH context. Separately test the three possible complete UTC "
            "decisions on 2026-12-15 after four fixed warm-up days. Neither combine nor extrapolate that one date."
        ),
        model=(
            "Warm-start the three prior peer encoders. Train a common market sign and two conditional magnitudes "
            "and individual net win, conditional net gain/loss magnitude, stress win and up direction. "
            "Training magnitudes bounded at +/-1500bp. Resolve each seed's conditional means, convert net to "
            "gross, shrink 25% toward market, then average. Select by fixed Brier + MAE objective on 2025 Q1. "
            "Evaluate Apr-Sep for diagnostics only. Do not retune on held-out data."
        ),
        policy=(
            "New clock derived from same 4h grid, 12h holds, 721-minute outcome lag, 28-day one-sided mature "
            "overforecast penalty from this forecast only, same risk checks and margin. Fixed peer rank on "
            "new eligible set is primary; pure margin choice is diagnostic. Reprice same sizes under stress. "
            "Control model frozen, no fees discounted, no artificial trades or execution permissions."
        ),
        feedback=(
            "Only matured 04/16 UTC signals within 28 days with 721 minute lag. No label reuse for fitting. "
            "Daily diagnostic reuses the same frozen monthly feedback history, no trading during warmup."
        ),
        gates=(
            "Original economic gates including >=30 tickets per month, monthly MAE below flat, >=30 multi-option "
            "decisions, >=12 active weeks, pooled and monthly max drawdown <=2% and monthly positive net above "
            "matched basket. Better than prior controls in both cost tiers with positive returns after dropping "
            "best week, ticket and asset. Frozen risk, direction and forecast error gates retained. Additionally "
            "require improved broad-market direction vs prior basket prediction and train-only majority, more "
            "entries than peer, improved net per ticket, positive net of newly added times at both costs, "
            "positive incremental gain after removing its best week. No promotion, one-day data diagnostic only."
        ),
        missing="Fail closed on any missing month or bad checksum. Keep monthly study independently valid if the supplemental day is unavailable.",
        sources=[
            "https://github.com/binance/binance-public-data",
            "https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md",
            "https://github.com/freqtrade/freqtrade/blob/develop/docs/lookahead-analysis.md",
        ],
    )
    check(
        len(archives.sources(p)) == 112 and not any(p["permissions"].values()),
        "wrong archive panel",
    )
    store.publish_file(ROOT / "protocol.json", data=store.encode(p))
    print(
        store.digest(ROOT / "protocol.json"),
        result["steps"],
        result["diagnostic_groups"],
    )


if __name__ == "__main__":
    freeze()
