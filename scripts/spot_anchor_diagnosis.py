"""Read the frozen 12h receipts, reproduce the prior policy and isolate the price correction."""

from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_swing_eval as old
from scripts import spot_swing_ledger as ledger
from scripts import spot_swing_model as old_model
from scripts import spot_tail_comparison as short
from scripts import spot_tail_data as d

ROOT = Path("artifacts/dec15-anchor-v1")
check = store.require


def inspect():
    p, spec = old.fit.validated()
    root = old.ROOT
    receipt = d.read(root / "research-receipt.json")
    refs = {
        name: store.digest(root / name)
        for name in (
            "protocol.json",
            "research-receipt.json",
            "models/model.json",
            "cross/result.json",
            "cross/long.jsonl",
            "cross/short.jsonl",
            "cross/forecasts.npz",
            "cross/verified.json",
            "recent/verified.json",
            "REPORT.md",
        )
    }
    check(
        receipt["verified"]
        and not receipt["promoted"]
        and refs["REPORT.md"] == receipt["report"]
        and all(
            receipt[k]["reconciled"]
            and receipt[k]["result"] == store.digest(root / k / "result.json")
            for k in ("cross", "recent")
        ),
        "bad readback",
    )
    r = d.read(root / "cross/result.json")
    for k, h in [
        ("forecasts.npz", "forecasts"),
        ("long.jsonl", "long_sha"),
        ("short.jsonl", "short_sha"),
    ]:
        check(refs["cross/" + k] == r[h], "part missing")
    with np.load(root / "cross/forecasts.npz", allow_pickle=False) as f:
        v = {k: f[k] for k in f}
    files = old.archives.inventory(p, "cross")
    batches = old.reconstruct(p, "cross", files, v, r["monthly"])
    stamps, paths, rows, _ = old.score.ev.pool(list(batches.values()))
    mask = old.econ.audit_mask(rows, stamps, paths)["swing"]
    check(mask.sum() == r["metrics"]["traded"], "fill count drift")
    raw = 0.5 * (v["swing_direct"] + v["swing_conditional"])
    full = v["swing_pred"]
    labels = v["swing_truth"]

    def metrics(scope):
        y = labels[scope]
        q = raw[scope]
        x = full[scope]
        return {
            "count": len(y),
            "mean_bp": float(y.mean()),
            "uncorrected_bp": float(q.mean()),
            "correction_bp": float((x - q).mean()),
            "forecast_bp": float(x.mean()),
            "bias_bp": float((x - y).mean()),
            "raw_bias_bp": float((q - y).mean()),
            "up_frequency": float((y > 0).mean()),
            "up_forecast": float((x > 0).mean()),
            "up_before": float((q > 0).mean()),
            "mae_without_offset": float(abs(q - y).mean()),
            "mae": float(abs(x - y).mean()),
        }

    # Counterfactual keeps all observed downside estimates and vetoes exactly unchanged.
    no_labels = {
        k: v[k]
        for k in (
            "eligible",
            "role_unfamiliar",
            "role_mixed",
            "tail_loss",
            "tail_excess",
            "tail_extreme",
            "fresh_extreme",
            "payoff_extreme",
        )
    }
    risks = {k: v["swing_" + k] for k in ("loss", "excess", "extreme")}
    chosen = old_model.rank(no_labels, {**risks, "pred": full})[0]
    check(np.array_equal(chosen, v["swing_pick"]), "previous ranking differs")
    raw_picks = old_model.rank(no_labels, {**risks, "pred": raw})[0]
    unshifted = old_model.schedule(stamps, raw_picks)
    levels = {}
    for key, slip in old.econ.LEVELS.items():
        long, _ = ledger.settle(stamps, paths, mask, slip)
        check(
            store.encode(long) == store.encode(r["long"]["swing"][key]["book"]),
            "previous settlement drift",
        )
        ablate, _ = ledger.settle(stamps, paths, unshifted, slip)
        matched, pnl = short.ledger(stamps, paths[:, :241], mask, slip)
        check(
            store.encode(matched) == store.encode(r["same_entry_4h"][key]),
            "matched comparison drift",
        )
        weeks = np.array([short.week(t) for t in stamps])
        profits = {
            week: float(pnl[weeks == week].sum())
            for week in sorted(set(weeks[mask.any(1)]))
        }
        best = max(profits, key=profits.get)
        without, _ = short.ledger(
            stamps, paths[:, :241], mask & (weeks != best)[:, None], slip
        )
        check(
            abs(without["net"] - matched["without_best_week"]) < 1e-7,
            "matched week drift",
        )
        levels[key] = {
            "swing": long,
            "same_entry_4h": matched,
            "same_entry_4h_without_best": without,
            "same_entry_4h_best_week": str(best),
            "without_upward_price_offset": ablate,
            "raw_overlap": int((unshifted & mask).sum()),
            "joint4": r["short"]["joint"][key],
            "joint12": r["long"]["joint_12h"][key]["book"],
            "memory4": r["short"]["roles_memory"][key],
            "memory12": r["long"]["roles_memory_12h"][key]["book"],
        }
    record = {
        "parent": receipt["receipt"],
        "parent_hashes": refs,
        "model_gpu": spec["gpu"],
        "levels": levels,
        "eligible": metrics(v["eligible"]),
        "selected": metrics(mask.ravel()),
        "description": "Previously seen panel. Ablation only, not a blind strategy score. No re-training, no execution.",
    }
    store.publish_file(ROOT / "diagnosis.json", data=store.encode(record))
    print(record["selected"], flush=True)
    for k, item in levels.items():
        print(
            k,
            {
                a: (x["tickets"], x["net"], x["drawdown_pct"])
                for a, x in item.items()
                if isinstance(x, dict)
            },
            flush=True,
        )
    return record


if __name__ == "__main__":
    inspect()
