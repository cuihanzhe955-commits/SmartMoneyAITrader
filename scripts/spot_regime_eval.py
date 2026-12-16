"""Common-grid, out-of-time regimes. Analysis does not issue signals to the running desk."""

from __future__ import annotations

import numpy as np

from scripts import spot_consensus_eval as benchmark
from scripts import spot_consensus_train as previous
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_regime_archives as archives
from scripts import spot_regime_cal as cal
from scripts import spot_regime_context as ctx
from scripts import spot_regime_data as data
from scripts import spot_regime_train as train
from scripts import spot_shadow_data as ds

check = ds.check
ROOT = data.ROOT


def attach(v, second, arm):
    choice = benchmark.screen(v, second)
    for field in ("pred", "sd", "up", "loss"):
        v[arm + "_" + field] = 0.5 * (v["old_" + field] + second[field])
    v[arm + "_net"] = tr.after_cost(v[arm + "_pred"], tr.SLIP)
    v[arm + "_flag"] = choice["consensus_flag"]
    v[arm + "_floor_net"] = choice["conservative_net_bp"]
    v[arm + "_cost_estimate"] = choice["forecast_cost_bp"]
    if arm == "consensus":
        v.update(choice)
        for key in ("pred", "net", "up", "sd", "loss"):
            v["agree_" + key] = v["old_" + key]


def predict(prices, scales, states, context, bundle, coeff):
    # No access to outcomes, further bars or realized regimes in the selector.
    base = ev.predict((bundle["previous"], bundle["legacy"], None), prices, scales)
    v = {name + "_" + k: a for name, m in base.items() for k, a in m.items()}
    baseline = previous.predict(bundle["enhanced"], prices, scales)
    raw = train.forecast(bundle["regime"], prices, scales, context)
    adjusted = {**raw, "pred": cal.apply(raw["pred"], states, coeff)}
    attach(v, baseline, "consensus")
    attach(v, raw, "raw")
    attach(v, adjusted, "regime")
    for name, forecaster in (("v18", baseline), ("state_raw", raw), ("state_cal", adjusted)):
        v[name + "_second"] = forecaster["pred"]
    check(
        not np.any(v["regime_flag"] & ~v["raw_flag"])
        and not np.any((v["raw_flag"] | v["agree_flag"] | v["consensus_flag"]) & ~v["old_flag"]),
        "eligibility bypass",
    )
    check(
        (v["regime_floor_net"][v["regime_flag"]] >= v["regime_cost_estimate"][v["regime_flag"]]).all(),
        "cost gate",
    )
    return v


def causal_check(hours, slots, stamps, origin):
    check(np.array_equal(ctx.context_indices(stamps, origin), slots), "hour alignment")
    for j in np.unique(slots):
        # Prefix ending exactly on the last permitted reference close.
        x, state, valid = ctx.context(hours["price"][j - 168 : j + 1])
        check(
            valid[-1]
            and state[-1] == hours["state"][j]
            and np.allclose(x[-1], hours["x"][j], atol=2e-5, rtol=1e-6),
            "market look-ahead check",
        )


def make_batch(p, m, inventory, hours, features, bundle, coeff):
    mat, stamps, slots, paths, stats = data.block(p, inventory, m, hours, "primary")
    causal_check(hours, slots, stamps, data.start(p["hours"][0]))
    regimes = hours["state"][slots].repeat(8)
    x = mat[:, :64].astype(np.float32)
    v = predict(x, mat[:, 64], regimes, features[slots], bundle, coeff)
    y = ((paths[:, -1] / paths[:, 0] - 1) * 1e4).ravel()
    drop = (paths[:, 1:].min(1) <= paths[:, 0] * 0.995).ravel()
    check(np.array_equal(y, mat[:, 65]) and np.array_equal(drop, mat[:, 66]), "outcome mismatch")
    v.update(timestamp=stamps.repeat(8), truth=y, drop=drop, market_state=regimes, hour_idx=slots.repeat(8))
    stats["states"] = data.counts(hours["state"][slots])
    stats["coverage"] = len(stamps) / stats["grid"]
    return (stamps, paths, v, tuple(p["arms"])), stats


def estimate(y, guess, mask):
    if not mask.any():
        return {"n": 0, "predicted": None, "realized": None, "mae": None, "bias": None, "over_pct": None}
    gap = guess[mask] - y[mask]
    return {
        "n": int(mask.sum()),
        "predicted": float(guess[mask].mean()),
        "realized": float(y[mask].mean()),
        "mae": float(np.mean(np.abs(gap))),
        "bias": float(gap.mean()),
        "over_pct": 100 * float((gap > 0).mean()),
    }


def diagnostics(batch):
    _, _, v, arms = batch
    y = v["truth"]
    result = {}
    for name, mask in (
        ("all", np.ones(len(y), bool)),
        ("legacy_candidates", v["old_flag"]),
        ("prior_consensus", v["consensus_flag"]),
        ("raw_signals", v["raw_flag"]),
        ("new_signals", v["regime_flag"]),
    ):
        result[name] = {key: estimate(y, v[key + "_pred"], mask) for key in ("consensus", "raw", "regime")}
    regimes = {}
    for state in (-1, 0, 1):
        rows = v["market_state"] == state
        detail = {"timestamps": int(rows.sum() // 8), "arms": {}}
        for a in arms:
            pick = rows & v[a + "_flag"]
            value = (
                float(tr.after_cost(y[pick], tr.SLIP).sum() * ev.books.TICKET / 1e4) if pick.any() else None
            )
            detail["arms"][a] = {
                "n": int(pick.sum()),
                "net": value,
                "opportunities": estimate(y, v[a + "_pred"], rows & v["old_flag"]),
            }
        regimes[str(state)] = detail
    return {"common": result, "states": regimes}


def analyze(batch, journal=None):
    report = benchmark.analyze(batch, journal)
    diag = diagnostics(batch)
    for key in batch[-1]:
        net = sum((g["arms"][key]["net"] or 0) for g in diag["states"].values())
        check(
            abs(net - (benchmark.ledger(report, key, "base")["net"] or 0)) < 1e-7,
            "regime attribution mismatch",
        )
    return report, diag


def verdict(monthly, total, quality, coverage):
    def mapped(r):
        return {"old": r["old"], "net": r["regime"]}

    gate = ev.gate({m: mapped(row) for m, row in monthly.items()}, mapped(total))
    reasons = gate["reasons"]
    if any(rec["coverage"] < 0.8 for rec in coverage.values()):
        reasons.append("coverage")
    if any(item["timestamps"] == 0 for item in quality["states"].values()):
        reasons.append("state_support")
    common = quality["common"]["legacy_candidates"]
    if not common["regime"]["n"] or common["regime"]["mae"] >= common["consensus"]["mae"]:
        reasons.append("common_error")
    for level in ("base", "stress"):
        row = benchmark.ledger(total, "regime", level)
        ref = benchmark.ledger(total, "consensus", level)
        if row["net"] is None or ref["net"] is None or row["net"] <= ref["net"]:
            reasons.append(level + ":prior_net")
        if (
            row["drawdown_pct"] is None
            or ref["drawdown_pct"] is None
            or row["drawdown_pct"] > ref["drawdown_pct"]
        ):
            reasons.append(level + ":prior_drawdown")
        rest = total["regime"]["costs"][level]["without_best_week"]
        if not rest or (rest["net"] or 0) <= 0:
            reasons.append(level + ":removed_week")
    return {**gate, "passed": not reasons, "profit_verified": False, "promotion": False, "live": False}


def evaluate(p, model_hash, receipt, emit):
    q = data.receipt(p, receipt)
    models, coeff = train.load(p, model_hash, receipt)
    full = ds.digest(ROOT / "inventory.json")
    inventory = data.roster(p, full, full=True)
    train_files = data.roster(p, q["inventory"])
    check(all(inventory[u] == item for u, item in train_files.items()), "training archives changed")
    folder = ROOT / "holdout"
    folder.mkdir(exist_ok=False)
    before = ds.save(
        folder / "before.json",
        {
            "model": model_hash,
            "full_inventory": full,
            "at": ds.ms(),
            "receipt": receipt,
            "protocol": archives.LOCK,
            "primary": p["primary"],
        },
    )
    hours = data.macro(p, inventory, include_test=True)
    with np.load(ROOT / "inputs/macro.npz", allow_pickle=False) as prefix:
        for name in ("x", "state", "valid"):
            check(
                np.array_equal(prefix[name], hours[name][: len(prefix[name])]),
                "later data altered past state",
            )
    market = train.augments(hours, models["macro"])
    monthly, diagnoses, coverage, batches = {}, {}, {}, []
    for m in p["primary"]:
        batch, coverage[m] = make_batch(p, m, inventory, hours, market, models, coeff)
        batches.append(batch)
        monthly[m], diagnoses[m] = analyze(batch)
        emit("reconciled", month=m, available=coverage[m]["available"], grid=coverage[m]["grid"])
    combined = ev.pool(batches)
    check((np.diff(combined[0]) >= 240 * data.MINUTE).all(), "overlapping marks")
    with (folder / "cashflows.jsonl").open("xb") as journal:
        total, quality = analyze(combined, journal)
    for name in p["arms"]:
        for level in ("base", "stress"):
            for key in ("tickets", "groups", "gross", "net", "fee", "slip"):
                value = sum((benchmark.ledger(row, name, level)[key] or 0) for row in monthly.values())
                check(
                    abs(value - (benchmark.ledger(total, name, level)[key] or 0)) < 1e-7,
                    "combined ledger differs",
                )
    with (folder / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **combined[2])
    result = {
        "before": before,
        "model": model_hash,
        "at": ds.ms(),
        "protocol": archives.LOCK,
        "receipt": receipt,
        "monthly": monthly,
        "total": total,
        "quality": quality,
        "by_month": diagnoses,
        "coverage": coverage,
        "gate": verdict(monthly, total, quality, coverage),
        "ledger": ds.digest(folder / "cashflows.jsonl"),
        "signals": ds.digest(folder / "predictions.npz"),
    }
    return ds.save(folder / "result.json", result)
