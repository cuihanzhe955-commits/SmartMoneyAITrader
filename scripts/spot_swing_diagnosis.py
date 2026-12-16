"""Audit the prior zero-trade outcome from frozen forecasts. Never change the control."""

from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr
from scripts import spot_payoff_fit as prior
from scripts import spot_payoff_ledger as ledger
from scripts import spot_tail_data as d

ROOT = Path("artifacts/dec15-swing-v1")
check = store.require


def investigate():
    root = prior.ROOT
    _, model = prior.validated()
    result = d.read(root / "result.json")
    summary = d.read(root / "verified.json")
    receipt = d.read(root / "research-receipt.json")
    refs = {
        k: store.digest(root / k)
        for k in (
            "protocol.json",
            "result.json",
            "models/model.json",
            "forecasts.npz",
            "verified.json",
            "tickets.jsonl",
            "research-receipt.json",
            "REPORT.md",
        )
    }
    check(
        receipt["verified"]
        and not receipt["promoted"]
        and summary["reconciled"]
        and refs["result.json"] == summary["sha256"]
        and refs["REPORT.md"] == receipt["report"]
        and refs["forecasts.npz"] == result["predictions"]
        and refs["tickets.jsonl"] == result["tickets"],
        "corrupt parent",
    )
    with np.load(root / "forecasts.npz", allow_pickle=False) as rows:
        v = {k: rows[k] for k in rows}
    size = len(v["truth"])
    rebuilt = ledger._payoff_mask(v, (size // 8, 8))
    check(
        not rebuilt.any()
        and result["independent"]["books"]["payoff"]["base"]["tickets"] == 0,
        "failed to reproduce abstention",
    )
    eligible = v["eligible"]
    margin = v["payoff_margin"]
    known = ~v["role_unfamiliar"]
    profitable = eligible & (v["payoff_net"] > 0)
    positive = eligible & (margin > 0)
    safe = eligible & known
    guards = {}
    for k in ("tail_extreme", "fresh_extreme", "payoff_extreme", "role_mixed"):
        hit = v[k] >= 0.25
        guards[k] = int((positive & hit).sum())
        safe &= ~hit

    def mark(mask):
        y = v["truth"][mask]
        net = tr.after_cost(y, tr.SLIP) / 400
        return {
            "rows": len(y),
            "timestamps": len(np.unique(v["timestamp"][mask])),
            "wins": int(np.count_nonzero(net > 0)),
            "adverse_300": int((v["observed_adverse"][mask] >= 300 - 1e-9).sum()),
            "gross_bp_mean": float(y.mean()) if len(y) else None,
            "forecast_bp_mean": float(v["payoff_pred"][mask].mean())
            if len(y)
            else None,
            "net": float(net.sum()),
            "stress": float(tr.after_cost(y, 2 * tr.SLIP).sum() / 400),
        }

    ranking = np.where(positive, margin, -np.inf).reshape(-1, 8)
    ix = np.flatnonzero(ranking.max(axis=1) > 0)
    chosen = np.zeros(size, bool)
    chosen[8 * ix + ranking[ix].argmax(axis=1)] = True
    example = mark(chosen)
    for name in ("joint", "roles_memory", "payoff"):
        check(
            abs(
                mark(v[name + "_flag"])["net"]
                - result["independent"]["books"][name]["base"]["net"]
            )
            < 1e-7,
            "ledger mismatch",
        )
    audit = {
        "parent_hashes": refs,
        "receipt": receipt["receipt"],
        "gpu": model["gpu"],
        "eligible": int(eligible.sum()),
        "net_positive": mark(profitable),
        "after_risk_margin": mark(positive),
        "also_familiar": mark(positive & known),
        "vetoes_overlap": guards,
        "safe_rows": int(safe.sum()),
        "best_safe_margin_bp": float(margin[safe].max()),
        "counterfactual_one_per_time_without_veto": example,
        "all_controls": {
            a: result["independent"]["books"][a]["base"]
            for a in ("roles_memory", "joint", "payoff")
        },
        "live": False,
        "promotion": False,
    }
    store.publish_file(ROOT / "diagnosis.json", data=store.encode(audit))
    print("vetoes", guards, "one-per-time", example, flush=True)
    return audit


if __name__ == "__main__":
    investigate()
