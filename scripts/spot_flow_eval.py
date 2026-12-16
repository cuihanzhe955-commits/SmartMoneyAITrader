"""Single-pass out-of-sample comparison with a matched price-only ablation."""

from __future__ import annotations

import numpy as np

from scripts import spot_consensus_eval as ce
from scripts import spot_flow_archives as a
from scripts import spot_flow_data as data
from scripts import spot_flow_train as ai
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_regime_eval as re
from scripts import spot_shadow_data as ds

ROOT = a.ROOT
check = ds.check


def attach(v, x, scale, model):
    norm, weights, bias = model
    for arm in ("price", "flow"):
        pred = ai.forecast(weights[arm], x, scale, norm, arm)
        choice = ai.decide(v["old_flag"], pred, bias[arm]["bias_bp"])
        v.update({f"{arm}_{k}": arr for k, arr in choice.items()})


def quality(batch):
    stamps, _, v, arms = batch
    truth = v["truth"]
    common = v["old_flag"]
    check(np.array_equal(v["timestamp"], stamps.repeat(8)), "timestamp")
    report = {}
    for role in arms:
        pred = v[role + "_pred"]
        up = v[role + "_up"]
        chosen = v[role + "_flag"]
        diag = {}
        for key, mask in [("all", np.ones(len(truth), bool)), ("common", common), ("selected", chosen)]:
            diag[key] = re.estimate(truth, pred, mask)
            if mask.any():
                moving = mask & (truth != 0)
                diag[key].update(
                    brier=float(np.mean((up[mask] - (truth[mask] > 0)) ** 2)),
                    direction_pct=float(np.mean((up[moving] > 0.5) == (truth[moving] > 0)) * 100)
                    if moving.any()
                    else None,
                    dip_brier=float(np.mean((v[role + "_loss"][mask] - v["drop"][mask]) ** 2)),
                )
            else:
                diag[key].update(brier=None, direction_pct=None, dip_brier=None)
        diag["flat_slots"] = int((~chosen.reshape(-1, 8).any(1)).sum())
        diag["slots"] = len(stamps)
        if role in ("flow", "price"):
            odds = common & (v[role + "_win"] > 0.5)
            cost = odds & (v[role + "_stress"] > 0)
            final = cost & (v[role + "_stress"] > v[role + "_buffer"])
            check(np.array_equal(chosen, final), "unexplained entries")
            diag["funnel"] = {
                "old": int(common.sum()),
                "odds": int(odds.sum()),
                "cost": int(cost.sum()),
                "risk": int(final.sum()),
            }
        report[role] = diag
    return report


def contrast(batch):
    v = batch[2]
    vals = tr.after_cost(v["truth"], tr.SLIP) * ev.books.TICKET / 1e4
    result = {}
    for ref in ("regime", "price"):
        both = v[ref + "_flag"] & v["flow_flag"]
        result[ref] = {}
        for name, mask in [
            ("kept", both),
            ("added", v["flow_flag"] & ~both),
            ("blocked", v[ref + "_flag"] & ~both),
        ]:
            result[ref][name] = {
                "n": int(mask.sum()),
                "positive": int((vals[mask] > 0).sum()),
                "net": float(vals[mask].sum()),
            }
    return result


def gate(monthly, total, diag, coverage):
    def pair(x):
        return {"old": x["old"], "net": x["flow"]}

    verdict = ev.gate({k: pair(x) for k, x in monthly.items()}, pair(total))
    reasons = verdict["reasons"]
    for m, r in monthly.items():
        if coverage[m]["coverage"] < 0.8:
            reasons.append(m + ":coverage")
        for level in ("base", "stress"):
            stats = ce.ledger(r, "flow", level)
            if (stats["net"] or 0) <= 0 or stats["drawdown_pct"] is None or stats["drawdown_pct"] > 2:
                reasons.append(m + ":" + level + ":net_or_drawdown")
    x = diag["flow"]["common"]
    prev = diag["regime"]["common"]
    for field in ("mae", "brier"):
        if not x["n"] or x[field] >= prev[field]:
            reasons.append("common_" + field)
    if ce.ledger(total, "flow", "base")["tickets"] <= ce.ledger(total, "regime", "base")["tickets"]:
        reasons.append("over_abstention")
    for level in ("base", "stress"):
        row = ce.ledger(total, "flow", level)
        for ref in ("regime", "price"):
            if (row["net"] or 0) <= max(0, ce.ledger(total, ref, level)["net"] or 0):
                reasons.append(level + ":compare_" + ref)
        rest = total["flow"]["costs"][level]["without_best_week"]
        if not rest or (rest["net"] or 0) <= 0:
            reasons.append(level + ":without_best_week")
    return {**verdict, "passed": not reasons, "profit_verified": False, "promotion": False, "live": False}


def reconcile(monthly, total, arms):
    for name in arms:
        for level in ("base", "stress"):
            for field in ("tickets", "groups", "gross", "net", "fee", "slip"):
                expected = sum(ce.ledger(x, name, level)[field] or 0 for x in monthly.values())
                check(
                    abs(expected - (ce.ledger(total, name, level)[field] or 0)) < 1e-7,
                    "monthly audit failed " + field,
                )


def evaluate(p, digest, emit):
    lock = a.read(ROOT / "sealed.json")
    check(
        lock["model"] == digest and lock["protocol"] == a.LOCK and lock["receipt"] == ai.RECEIPT,
        "unsealed model",
    )
    roster = a.inventory(p)
    bundle, coeff = data.frozen(p)
    model = ai.load(p, digest)
    folder = ROOT / "holdout"
    folder.mkdir(exist_ok=False)
    before = ds.save(
        folder / "before.json",
        {
            "timestamp": ds.ms(),
            "lock": ds.digest(ROOT / "sealed.json"),
            "primary": p["primary"],
            "secondary": p["secondary"],
            "control": p["control"],
        },
    )
    coverage, by_month, monthly, batches, changes = {}, {}, {}, {}, {}
    for role in ("primary", "secondary"):
        for month in p[role]:
            (stamps, paths, v, x, scale), stats = data.block(p, month, roster, bundle, coeff, role)
            attach(v, x, scale, model)
            batch = (stamps, paths, v, tuple(p["arms"]))
            batches[month] = batch
            coverage[month] = stats
            monthly[month] = ce.analyze(batch)
            by_month[month] = quality(batch)
            changes[month] = contrast(batch)
            emit("reconciled", month=month, available=stats["available"], grid=stats["grid"])
    combined = ev.pool([batches[m] for m in sorted(batches)])
    check((np.diff(combined[0]) >= 240 * data.MINUTE).all(), "overlap")
    with (folder / "cashflows.jsonl").open("xb") as out:
        total = ce.analyze(combined, out)
    reconcile(monthly, total, p["arms"])
    diag = quality(combined)
    gates = {"all": gate(monthly, total, diag, coverage)}
    for role in ("primary", "secondary"):
        subset = {k: monthly[k] for k in p[role]}
        batch = ev.pool([batches[m] for m in sorted(subset)])
        part = ce.analyze(batch)
        reconcile(subset, part, p["arms"])
        gates[role] = gate(subset, part, quality(batch), coverage)
    with (folder / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **combined[2])
    result = {
        "protocol": a.LOCK,
        "before": before,
        "model": digest,
        "receipt": ai.RECEIPT,
        "at": ds.ms(),
        "monthly": monthly,
        "by_month": by_month,
        "total": total,
        "quality": diag,
        "contrast": changes,
        "changes": contrast(combined),
        "coverage": coverage,
        "gates": gates,
        "passed": all(v["passed"] for v in gates.values()),
        "ledger": ds.digest(folder / "cashflows.jsonl"),
        "predictions": ds.digest(folder / "predictions.npz"),
        "live": False,
        "promotion": False,
        "profit_verified": False,
    }
    return ds.save(folder / "result.json", result)
