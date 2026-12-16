"""Audit the pre-committed Q4 GPU study. Close-to-close sensitivities are not trade P&L."""

from __future__ import annotations

import argparse
import hashlib

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_gpu as gpu, spot_shadow_gpu_data as data
from scripts.spot_demo_feedback import cost_factor

ROOT = data.ROOT
FEE = 0.001
SLIP = 0.0015


def predictions(month, p, metadata, weights):
    ds.check(month in p["blind"], "invalid blind month")
    close = data.prices(month, p)
    r = data.panel(close, p["assets"], 5)
    new = gpu.ensemble(weights["candidate"], r["x"], r["scale"])
    historic = gpu.tcn_predict(weights["historical"], close, p["assets"], r["minute"])
    count = len(r["target"])
    assets = np.tile(np.arange(len(p["assets"])), count // len(p["assets"]))
    prior = np.asarray(metadata["validation"]["down_by_coin"])[assets]
    co = metadata["candidate"]["scale"]
    return dict(
        minute=r["minute"],
        day=int(month.replace("-", "")) * 100 + 1 + r["minute"] // 1440,
        asset=assets,
        observed=r["target"],
        path=r["drop"],
        lagged=r["next_return"],
        estimate=co * new[:, 0],
        legacy=metadata["historical"]["scale"] * historic,
        up=new[:, 1],
        down=new[:, 2],
        rise50=new[:, 3],
        loss50=new[:, 4],
        spread_models=co * new[:, 5],
        reversal=r["reversal"],
        prior=prior,
    )


def quality(y, pred):
    ds.check(
        y.shape == pred.shape and np.isfinite(pred).all() and np.isfinite(y).all(), "bad prediction vector"
    )
    up, down = y > 0, y < 0
    moving = up | down
    ok = (y * pred) > 0
    correct = int(ok.sum())
    err = np.abs(y - pred)
    return dict(
        n=len(y),
        mae=float(err.mean()),
        rmse=float(np.sqrt((err**2).mean())),
        down_mae=float(err[down].mean()) if down.any() else None,
        moving=int(moving.sum()),
        correct=correct,
        accuracy=float(ok[moving].mean()) if moving.any() else None,
        up_correct=int((ok & up).sum()),
        down_correct=int((ok & down).sum()),
        balanced=0.5 * float(ok[up].mean() + ok[down].mean()) if up.any() and down.any() else None,
    )


def cost_proxy(pred, delayed):
    """Stress the same signal set. An execution cannot be inferred from these closes."""
    ds.check(
        pred.shape == delayed.shape
        and np.isfinite(delayed).all()
        and (delayed > -1).all()
        and np.isfinite(pred).all(),
        "missing price proxy",
    )
    base = cost_factor(FEE, SLIP)
    stress = cost_factor(FEE, SLIP * 2)
    threshold = (1.0 / base - 1.0) * 1e4
    selected = delayed[pred > threshold]

    def profile(factor):
        if not len(selected):
            return dict(mean_bp=None, ex_best_bp=None, positive=None)
        bp = ((1 + selected) * factor - 1) * 1e4
        return dict(
            mean_bp=float(bp.mean()),
            ex_best_bp=float((bp.sum() - bp.max()) / (len(bp) - 1)) if len(bp) > 1 else None,
            positive=int((bp > 0).sum()),
        )

    return dict(
        n=len(selected),
        min_required_bp=threshold,
        max_estimated_bp=float(pred.max()),
        conditional_bp=float(selected.mean() * 1e4) if len(selected) else None,
        base=profile(base),
        stress=profile(stress),
        unobserved=["book", "exchange fills", "impact"],
    )


def summary(rows, m):
    y = rows["observed"][m]
    ds.check(len(y) > 0, "empty blind period")
    moving = y != 0
    q = {name: quality(y, rows[name][m]) for name in ("estimate", "legacy")}
    q["zero"] = quality(y, np.zeros_like(y))
    q["up_head"] = quality(y, np.sign(rows["up"][m] - 0.5))
    q["reversal"] = quality(y, rows["reversal"][m] * 1e4)
    # Direction-only references do not forecast a return magnitude.
    for k in ("up_head", "reversal"):
        for key in ("mae", "rmse", "down_mae"):
            q[k].pop(key)
    for k in ("estimate", "legacy"):
        q[k]["proxy"] = cost_proxy(rows[k][m], rows["lagged"][m])
    q["up"] = int((y > 0).sum())
    q["down"] = int((y < 0).sum())
    q["constant_best"] = max(q["up"], q["down"]) / int(moving.sum()) if moving.any() else None
    q["adverse_mae"] = float(np.abs(rows["down"][m] - np.maximum(0, -y)).mean())
    q["zero_adverse_mae"] = float(np.maximum(0, -y).mean())
    q["brier"] = float(((rows["loss50"][m] - rows["path"][m]) ** 2).mean())
    q["prior_brier"] = float(((rows["prior"][m] - rows["path"][m]) ** 2).mean())
    q["rise_brier"] = float(((rows["rise50"][m] - (y > 50)) ** 2).mean())
    return q


def gate(monthly, pool):
    reasons = []
    for m, x in monthly.items():
        if not x["estimate"]["mae"] < min(x["legacy"]["mae"], x["zero"]["mae"]):
            reasons.append(m + ":mae")
        proxy = x["estimate"]["proxy"]
        if proxy["n"] < 30 or proxy["stress"]["mean_bp"] is None or proxy["stress"]["mean_bp"] <= 0:
            reasons.append(m + ":cost")
    refs = [
        pool["estimate"]["accuracy"],
        pool["legacy"]["accuracy"],
        pool["reversal"]["accuracy"],
        pool["constant_best"],
    ]
    if None in refs or refs[0] <= max(refs[1:]):
        reasons.append("direction")
    return dict(research_only=not reasons, failed=reasons, profit_verified=False, execution="none")


def paired_mae(y, score, ref, days):
    keys, idx = np.unique(days, return_inverse=True)
    diff = np.abs(y - score) - np.abs(y - ref)
    values = np.bincount(idx, weights=diff) / np.bincount(idx)
    samples = np.random.default_rng(414).choice(values, (5000, len(values))).mean(axis=1)
    return dict(
        n=len(keys),
        better_days=int((values < 0).sum()),
        mean=float(values.mean()),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def evaluate(folder):
    p = data.plan()
    meta, weights = gpu.load(folder)
    splits = {m: predictions(m, p, meta, weights) for m in p["blind"]}
    rows = {k: np.concatenate([v[k] for v in splits.values()]) for k in next(iter(splits.values()))}
    by_asset = {asset: summary(rows, rows["asset"] == i) for i, asset in enumerate(p["assets"])}
    monthly = {m: summary(rows, rows["day"] // 100 == int(m.replace("-", ""))) for m in p["blind"]}
    total = summary(rows, np.ones(len(rows["day"]), dtype=bool))
    paired = {
        k: paired_mae(rows["observed"], rows["estimate"], v, rows["day"])
        for k, v in (("legacy", rows["legacy"]), ("flat", np.zeros_like(rows["legacy"])))
    }
    digest = hashlib.sha256()
    for name, values in sorted(rows.items()):
        digest.update(name.encode() + np.ascontiguousarray(values).tobytes())
    result = dict(
        protocol=data.PROTOCOL,
        authority="offline-paper-only",
        score_code=ds.digest(__file__),
        trainer=ds.digest(folder / "model.json"),
        archives=data.TEST,
        gate=gate(monthly, total),
        days=paired,
        pooled=total,
        monthly=monthly,
        by_asset=by_asset,
        logical_rows_sha256=digest.hexdigest(),
    )
    return result, rows


def execute(operation, folder):
    result, ledger = evaluate(folder)
    path = folder / "holdout.json"
    if operation == "score":
        with (folder / "predictions.npz").open("xb") as f:
            np.savez_compressed(f, **ledger)
        ds.save(path, result)
    else:
        ds.check(ds.encode(result) == path.read_bytes(), "changed price results")
        with np.load(folder / "predictions.npz", allow_pickle=False) as raw:
            ds.check(
                set(raw.files) == set(ledger) and all(np.array_equal(raw[k], v) for k, v in ledger.items()),
                "changed prediction data",
            )
    print(operation, result["gate"], result["logical_rows_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["score", "recheck"])
    parser.add_argument("--folder", default="ensemble")
    arg = parser.parse_args()
    ds.check(
        arg.folder.isascii() and arg.folder.isalnum() and len(arg.folder) < 30, "invalid model directory"
    )
    execute(arg.phase, ROOT / arg.folder)
