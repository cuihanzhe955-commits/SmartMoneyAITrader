"""Single-pass unseen-month comparison. A quality veto can only remove old signals."""

from __future__ import annotations

import numpy as np

from scripts import spot_filter_data as data
from scripts import spot_filter_train as train
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_shadow_data as ds

check = ds.check


def masks(v, score, cut):
    original = v["old_flag"]
    check(
        original.ndim == 1
        and original.dtype == bool
        and np.ndim(cut) == 0
        and np.isfinite(cut)
        and all(
            a.shape == original.shape and np.isfinite(a).all()
            for a in (score, v["net_net"], v["net_net_sd"], v["net_up"])
        ),
        "invalid scores",
    )
    keep = original & (score >= cut)
    agree = original & (v["net_net"] > v["net_net_sd"]) & (v["net_up"] > 0.5)
    return {"filter": keep, "rejected": original & ~keep, "agree": agree}


def quality(model, bundle, x, scale):
    members, mu, std, _ = model
    features = train.features(x, scale, ev.predict(bundle, x, scale))
    return train.scores(members, train.standard(features, mu, std))


def arm(batch, score, cut):
    stamps, paths, v, _ = batch
    flags = masks(v, score, cut)
    fields = {**v, "quality_score": score}
    # Keep the exact old forecast and costs. Only eligibility differs across screens.
    for name, selected in flags.items():
        fields.update({name + "_" + k: v["old_" + k] for k in ("pred", "net", "loss", "sd", "up")})
        fields[name + "_flag"] = selected
    return stamps, paths, fields, ("old", "net", "agree", "filter", "rejected")


def batch_for_month(bars, month, p, bundle, model):
    base = ev.batches(bars, month + "-01", bundle, p["assets"])
    panel = d.hd.panel(bars, p["assets"], False)
    calibrated = quality(model, bundle, panel["x"], panel["scale"])
    # Parent verifies each first-stage prediction too. Rebuild the filter using only t and prior bars.
    online = [ev.past.online(bars[t - 915 : t + 1]) for t in panel["minute"][:: ev.WIDTH]]
    causal = quality(
        model, bundle, np.concatenate([o[0] for o in online]), np.concatenate([o[1] for o in online])
    )
    cut = model[-1]
    check(
        np.allclose(calibrated, causal, atol=1e-4, rtol=0)
        and np.array_equal(calibrated >= cut, causal >= cut),
        "filter causal parity",
    )
    return arm(base, causal, cut)


def book(report, name, level):
    return report[name]["books"]["signal"][level]


def reconciliation(report):
    result = {}
    for level in ("base", "stress"):
        old, keep, reject = [book(report, n, level) for n in ("old", "filter", "rejected")]
        for key in ("tickets", "gross", "net", "fee", "slip"):
            check(
                abs((old[key] or 0) - (keep[key] or 0) - (reject[key] or 0)) < 1e-7,
                "partition mismatch: " + key,
            )
        fraction = keep["tickets"] / old["tickets"] if old["tickets"] else None
        # Each ticket uses the same 25 USDT and four hours. Diagnostic only, not an executable sizing rule.
        result[level] = {
            "retained": fraction,
            "net_change": (keep["net"] or 0) - (old["net"] or 0),
            "same_ticket_hours_excess": keep["net"] - fraction * old["net"] if keep["tickets"] else None,
        }
    return result


def gate(monthly, total):
    def as_parent(r):
        return {"old": r["old"], "net": r["filter"]}

    result = ev.gate({m: as_parent(r) for m, r in monthly.items()}, as_parent(total))
    reasons = result["reasons"]
    for level in ("base", "stress"):
        old = book(total, "old", level)
        kept = book(total, "filter", level)
        if not 0 < kept["tickets"] < old["tickets"]:
            reasons.append(level + ":no_selectivity")
        if (
            kept["drawdown_pct"] is None
            or old["drawdown_pct"] is None
            or kept["drawdown_pct"] > old["drawdown_pct"]
        ):
            reasons.append(level + ":worse_drawdown")
    return {**result, "passed": not reasons, "profit_verified": False}


def evaluate(p, model_hash, folder, emit):
    model = train.load(p, data.ROOT / "models", model_hash)
    bundle = ev.controls(d.plan(), p["models"], "primary")
    folder.mkdir(exist_ok=False)
    ds.save(
        folder / "before.json",
        {
            "at": ds.ms(),
            "model": model_hash,
            "protocol": data.LOCK,
            "source": data.source_hashes(),
            "inventory": train.MANIFEST,
        },
    )
    monthly = {}
    compare = {}
    batches = []
    sizes = {}
    for month in p["primary"]:
        bars = data.prices(p, train.MANIFEST, month, "primary")
        batch = batch_for_month(bars, month, p, bundle, model)
        batches.append(batch)
        monthly[month] = ev.report(batch)
        compare[month] = reconciliation(monthly[month])
        sizes[month] = {"minutes": len(bars), "decisions": len(batch[0]), "asset_rows": bars.size}
        emit("month_reconciled", month=month, **sizes[month])
    combined = ev.pool(batches)
    check((np.diff(combined[0]) >= 240 * 60_000).all(), "overlapping cohorts")
    with (folder / "cashflows.jsonl").open("xb") as journal:
        total = ev.report(combined, journal)
    compare["total"] = reconciliation(total)
    for key in p["controls"]:
        for level in ("base", "stress"):
            for field in ("net", "tickets", "gross", "fee", "slip"):
                per = sum(book(r, key, level)[field] or 0 for r in monthly.values())
                check(abs(per - (book(total, key, level)[field] or 0)) < 1e-7, "monthly mismatch")
    with (folder / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **combined[2])
    result = {
        "at": ds.ms(),
        "monthly": monthly,
        "total": total,
        "comparison": compare,
        "tests": sizes,
        "model": model_hash,
        "protocol": data.LOCK,
        "gate": gate(monthly, total),
        "predictions": ds.digest(folder / "predictions.npz"),
        "ledger": ds.digest(folder / "cashflows.jsonl"),
        "before": ds.digest(folder / "before.json"),
        "research_only": True,
    }
    return ds.save(folder / "result.json", result)
