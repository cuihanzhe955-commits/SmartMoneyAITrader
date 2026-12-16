"""Paired economic and calibration diagnostics, shared by historical and prospective observations."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from scripts import spot_amplitude_data as d
from scripts import spot_amplitude_train as model
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_horizon_score as h

WIDTH = len(d.ASSETS)
MINUTE = 60_000
LEVELS = (("base", h.SLIP), ("stress", 2 * h.SLIP))
RANKS = ("old_rank", "new_rank")


def iso(ms):
    return datetime.fromtimestamp(int(ms) / 1000, UTC).isoformat()


def overshoot(y, point, scope):
    """All scoped cases form the denominator, even for a zero/negative forecast."""
    true, pred = y[scope], point[scope]
    if not len(true):
        return {"n": 0}
    gap = pred - true
    excess = np.maximum(0, np.maximum(pred, 0) - np.maximum(true, 0))
    return {
        "n": len(true),
        "forecast_bp": float(pred.mean()),
        "actual_bp": float(true.mean()),
        "signed_gap_bp": float(gap.mean()),
        "mae_bp": float(np.abs(gap).mean()),
        "positive_excess_bp": float(excess.mean()),
        "excess_rate": float((excess > 0).mean()),
        "upside_missed_bp": float(np.maximum(0, np.maximum(true, 0) - np.maximum(pred, 0)).mean()),
        "net_positive": int((true > model.BPS).sum()),
        "sign_correct": int((true * pred > 0).sum()),
        "flat_mae_bp": float(np.abs(true).mean()),
    }


def decision_row(pred, i, name):
    arm = pred[name.removesuffix("_rank")]
    span = slice(i * WIDTH, (i + 1) * WIDTH)
    if name in RANKS:
        point = arm["pred"][span]
        # A degenerate constant model has no ranking. Never make a synthetic pick by asset order.
        return (point == point.max()) if (point == point.max()).sum() == 1 else np.zeros(WIDTH, bool)
    return arm["flag"][span]


def make_entry(path, at_ms, mask, rng):
    start = at_ms + MINUTE
    year, week, _ = datetime.fromtimestamp(start / 1000, UTC).isocalendar()
    row = {
        "when": iso(start),
        "end": iso(start + 240 * MINUTE),
        "week": f"{year}-W{week:02d}",
        "k": int(mask.sum()),
        "symbols": [a for a, yes in zip(d.ASSETS, mask, strict=True) if yes],
        "ledgers": {},
    }
    for mode in h.MODES:
        allocation = h.exposure(mask, mode, rng)
        row["ledgers"][mode] = {key: h.reprice(path, allocation, slip) for key, slip in LEVELS}
    return row


def paired(pred, truth, drop, stamps, paths):
    """stamps in ms are the bar-close boundaries. Each path starts one minute later."""
    count = len(stamps)
    ds.check(
        count > 0
        and truth.shape == drop.shape == (count * WIDTH,)
        and paths.shape == (count, 241, WIDTH)
        and np.isfinite(paths).all()
        and (paths > 0).all()
        and np.all(np.diff(stamps) >= 240 * MINUTE)
        and set(pred) == set(model.ARMS),
        "invalid decision grid",
    )
    actual = ((paths[:, -1] / paths[:, 0] - 1) * 1e4).ravel()
    adverse = (paths[:, 1:].min(axis=1) <= paths[:, 0] * 0.995).ravel()
    ds.check(np.allclose(actual, truth, rtol=0, atol=1e-8) and np.array_equal(drop, adverse), "label leakage")
    cases = {name: [] for name in (*model.ARMS, *RANKS)}
    vec = {"stamp": stamps.repeat(WIDTH), "target": truth, "drop": drop}
    for name, arm in pred.items():
        ds.check(
            all(a.shape == truth.shape and np.isfinite(a).all() for a in arm.values())
            and arm["flag"].dtype == np.bool_
            and np.all((arm["loss"] >= 0) & (arm["loss"] <= 1))
            and np.array_equal(arm["flag"], h.choose(arm["pred"], arm["sd"], arm["up"])),
            "broken forecast",
        )
        vec.update({name + "_" + field: a for field, a in arm.items()})
    for i, (stamp, series) in enumerate(zip(stamps, paths, strict=True)):
        masks = {name: decision_row(pred, i, name) for name in cases}
        if not all(masks[name].sum() == 1 for name in RANKS):
            for name in RANKS:
                masks[name] = np.zeros(WIDTH, bool)
        for name, select in masks.items():
            if select.any():
                cases[name].append(make_entry(series, int(stamp), select, np.random.default_rng(int(stamp))))
    return vec, cases


def summarise(v, books):
    result = {}
    y = v["target"]
    for arm in model.ARMS:

        def item(k, arm=arm):
            return v[arm + "_" + k]

        ledger = h.report(
            {
                "target": y,
                "pred": item("pred"),
                "sd": item("sd"),
                "flag": item("flag"),
                "loss": item("loss"),
                "actual_drop": v["drop"],
            },
            books[arm],
        )
        ledger.update(
            all=overshoot(y, item("pred"), np.ones(len(y), bool)),
            on_old=overshoot(y, item("pred"), v["old_flag"]),
            on_old_up=overshoot(y, item("pred"), v["old_pred"] > 0),
            on_own=overshoot(y, item("pred"), item("flag")),
            prob_brier=float(np.mean((item("up") - (y > 0)) ** 2)),
        )
        result[arm] = ledger
    for name in RANKS:
        result[name] = {level: h.ledger(books[name], "signal", level) for level, _ in LEVELS}
    ds.check(
        result["old_rank"]["base"]["tickets"] == result["new_rank"]["base"]["tickets"], "ranking mismatch"
    )
    return result


def pool(batches):
    ds.check(len(batches) > 0, "no valid labels")
    v = {key: np.concatenate([b[0][key] for b in batches]) for key in batches[0][0]}
    books = {key: [row for b in batches for row in b[1][key]] for key in batches[0][1]}
    ds.check(np.all(np.diff(v["stamp"][::WIDTH]) >= 240 * MINUTE), "duplicate or overlapping stamp")
    return v, books


def verdict(months, total):
    gates = {name: h.gate({m: r[name] for m, r in months.items()}, total[name]) for name in model.ARMS}
    original, candidate = total["old"], total["new"]
    reasons = []
    if candidate["on_old"]["n"] < 30:
        reasons.append("too_few_control_triggers")
    else:
        for key in ("mae_bp", "signed_gap_bp", "positive_excess_bp"):
            if abs(candidate["on_old"][key]) >= abs(original["on_old"][key]):
                reasons.append("on_old_" + key)
    for key in ("mae_bp", "positive_excess_bp"):
        if candidate["all"][key] >= original["all"][key]:
            reasons.append("overall_" + key)
    return {
        "arms": gates,
        "paired_failures": reasons,
        "research_pass": not reasons and not gates["new"]["failures"],
        "execution": "none",
        "profit_verified": False,
    }


def audit_rows(books):
    for name, group in books.items():
        for row in group:
            audit = {k: v for k, v in row.items() if k != "ledgers"}
            audit["arm"] = name
            audit["values"] = {
                mode: {level: parts for level, (_, parts) in branches.items()}
                for mode, branches in row["ledgers"].items()
            }
            yield audit
