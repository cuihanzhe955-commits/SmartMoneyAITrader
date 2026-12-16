"""Historical development data only. Describe upper-tail forecast errors, never an order."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import spot_conditional_fit as fit
from scripts import spot_model_store as store
from scripts.spot_model_store import require as check

ROOT = Path("artifacts/dec16-pickbias-v1")
TARGETS = fit.model.TARGETS


def metrics(pred, truth, mask):
    check(pred.shape == truth.shape == mask.shape and mask.dtype == bool, "bad mask")
    check(np.isfinite(pred).all() and np.isfinite(truth).all(), "nonfinite return")
    x, y = pred[mask], truth[mask]
    if not x.size:
        return {
            "count": 0,
            "expected_bp": None,
            "observed_bp": None,
            "signed_bp": None,
            "absolute_bp": None,
            "overshoot_bp": None,
        }
    return {
        "count": int(x.size),
        "expected_bp": float(x.mean()),
        "observed_bp": float(y.mean()),
        "signed_bp": float((x - y).mean()),
        "absolute_bp": float(np.abs(x - y).mean()),
        "overshoot_bp": float(np.maximum(x - y, 0).mean()),
    }


def source(p, spec):
    data = fit.previous.data
    d = data.d
    frozen = d.plan()
    check(
        p["calibrate"] == frozen["calibrate"]
        and p["train_assets"] == frozen["train_assets"],
        "split",
    )
    frames = []
    for month in p["calibrate"]:
        z = [d.development(frozen, sym, month) for sym in p["train_assets"]]
        bars, tape = (np.stack(a, axis=1) for a in zip(*z, strict=True))
        idx = data.grid(bars, tape, "calibrate")
        x, _ = data.features(
            bars, tape, idx, spec["data"]["norm"], d.arch.rd.start(month)
        )
        frames.append((x, data.labels(bars, idx)[0]))
    X, y = (np.concatenate(c) for c in zip(*frames, strict=True))
    for v, k in ((X, 0), (y, 2)):
        check(
            sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            == spec["data"]["sha256"]["calibrate"][k],
            "input hash mismatch",
        )
    return X, y


def run():
    p, latest = fit.validated()
    check(not any(p["permissions"].values()), "offline only")
    torch = fit.train.prepare()
    x, y = source(p, latest)
    target = y.reshape(-1, 8)[:, TARGETS]
    preds, out = {}, {}
    for name, module in (
        ("choice", fit.cash),
        ("factor", fit.repaired),
        ("conditional", fit),
    ):
        spec = module.validated()[1]
        check(spec["data"] == latest["data"], "data mismatch")
        raw = module.predict(torch, module.nets(torch, spec), x)
        check(
            abs(
                module.model.metrics(raw, y)["mae_bp"]
                - spec["calibration_metrics"]["mae_bp"]
            )
            < 1e-6,
            "forecast drift",
        )
        pred = raw["pred"].reshape(-1, 8)[:, TARGETS]
        preds[name] = pred
        out[name] = {"model": store.digest(module.OUT / "model.json")}
    # Use the same old high forecast set in every comparison, not a fresh winner per model.
    reference = preds["factor"]
    winner = np.arange(6)[None, :] == reference.argmax(1)[:, None]
    masks = {
        "all": np.ones_like(target, bool),
        "factor_top": winner,
        "factor_positive_net": fit.policy.spread.tide.after_cost(reference) > 0,
    }
    for name, pred in preds.items():
        out[name].update({k: metrics(pred, target, mask) for k, mask in masks.items()})
        for k in masks:
            print(name, k, out[name][k], flush=True)
    store.publish_file(
        ROOT / "calibration.json",
        data=store.encode(
            {
                "months": p["calibrate"],
                "assets": [p["train_assets"][k] for k in TARGETS],
                "dataset": latest["data"]["sha256"]["calibrate"],
                "rows": out,
                "protocol": store.digest(fit.ROOT / "protocol.json"),
                "execution": "none",
                "scope": "Historical calibration only, forecasts before selection and rolling debits, no simulated trades.",
            }
        ),
    )
