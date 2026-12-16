"""Evaluate the same re-fitted legacy opportunity set at matched costs. No automatic promotion."""

from __future__ import annotations

import numpy as np

from scripts import spot_consensus_data as data
from scripts import spot_consensus_train as train
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds
from scripts.spot_consensus_metrics import metrics

check = ds.check


def screen(v, second):
    old = v["old_flag"]
    check(old.ndim == 1 and old.dtype == bool, "legacy eligibility")
    fields = [v[k] for k in ("old_pred", "old_sd", "net_net", "net_net_sd", "net_up")]
    fields.extend(second[k] for k in ("pred", "sd", "up", "loss"))
    check(
        all(a.shape == old.shape and np.isfinite(a).all() for a in fields)
        and all((a >= 0).all() for a in [v["old_sd"], v["net_net_sd"], second["sd"]])
        and all(((a >= 0) & (a <= 1)).all() for a in [v["net_up"], second["up"], second["loss"]]),
        "bad forecasts",
    )
    # Exactly the historical double-consent rule, no veto from the saturated allocation head.
    agree = old & (v["net_net"] > v["net_net_sd"]) & (v["net_up"] > 0.5)
    floor2 = second["pred"] - second["sd"]
    updated = old & (tr.after_cost(floor2, tr.SLIP) > 0) & (second["up"] > 0.5)
    lower = 0.5 * (v["old_pred"] - v["old_sd"] + floor2)
    gross = lower / tr.ENTRY
    net = tr.after_cost(lower, tr.SLIP)
    stress = tr.after_cost(lower, 2 * tr.SLIP)
    costs = gross - net
    mask = updated & (costs > 0) & (net >= costs) & (stress > 0)
    return {
        "agree_flag": agree,
        "updated_flag": updated,
        "consensus_flag": mask,
        "conservative_gross_bp": gross,
        "conservative_net_bp": net,
        "forecast_cost_bp": costs,
        "conservative_stress_bp": stress,
    }


def make_batch(bars, month, p, bundle):
    ref = (bundle["previous"], bundle["legacy"], None)
    stamps, paths, v, _ = ev.batches(bars, month + "-01", ref, p["assets"])
    panel = d.hd.panel(bars, p["assets"], False)
    enhanced = train.predict(bundle["enhanced"], panel["x"], panel["scale"])
    check_on_panel = screen(v, enhanced)
    # From scratch at each t, without any of the return path. Check the agreement masks,
    # as agreement does not imply the original net policy's buy flag.
    past = [ev.past.online(bars[i - 915 : i + 1]) for i in panel["minute"][:: ev.WIDTH]]
    x, scale = [np.concatenate(part) for part in zip(*past, strict=True)]
    original = ev.predict(ref, x, scale)
    causal = {name + "_" + k: a for name, m in original.items() for k, a in m.items()}
    second = train.predict(bundle["enhanced"], x, scale)
    flags = screen(causal, second)
    for key, item in flags.items():
        check(
            np.array_equal(item, check_on_panel[key])
            if key.endswith("_flag")
            else np.allclose(item, check_on_panel[key], atol=0.001, rtol=1e-6),
            "causal disagreement: " + key,
        )
    check(all(np.allclose(second[k], enhanced[k], atol=0.001, rtol=1e-6) for k in second), "lookahead check")
    v = {**v, **causal, **flags, **{"enhanced_" + k: a for k, a in second.items()}}
    for key in ("pred", "net", "up", "sd", "loss"):
        v["agree_" + key] = v["old_" + key]
    for key in ("pred", "up", "sd", "loss"):
        # The mean of marginal sigmas is a conservative dispersion bound, not a confidence interval.
        values = 0.5 * (v["old_" + key] + second[key])
        v["updated_" + key] = values
        v["consensus_" + key] = values
    for name in ("updated", "consensus"):
        v[name + "_net"] = tr.after_cost(v[name + "_pred"], tr.SLIP)
    check(
        not np.any(v["consensus_flag"] & ~v["updated_flag"])
        and not np.any((v["agree_flag"] | v["updated_flag"]) & ~v["old_flag"]),
        "unrequested position",
    )
    return stamps, paths, v, tuple(p["arms"])


def ledger(report, name, level):
    return report[name]["books"]["signal"][level]


def analyze(batch, journal=None):
    stamps, paths, v, arms = batch
    r = ev.report(batch, journal)
    for name in arms:
        mask = v[name + "_flag"].reshape(-1, ev.WIDTH)
        r[name]["costs"] = metrics(stamps, paths, mask, r[name]["books"]["signal"])
        r[name]["expected_net_per_ticket"] = (
            float(np.mean(v[name + "_net"][mask.ravel()]) * ev.books.TICKET / 1e4) if mask.any() else None
        )
    selected = v["consensus_flag"]
    if selected.any():
        r["consensus"]["conservative_net_per_ticket"] = float(
            np.mean(v["conservative_net_bp"][selected]) * ev.books.TICKET / 1e4
        )
        check((v["conservative_net_bp"][selected] >= v["forecast_cost_bp"][selected]).all(), "margin bypass")
    return r


def verdict(monthly, total, complete):
    def parent(r):
        return {"old": r["old"], "net": r["consensus"]}

    verdict = ev.gate({m: parent(q) for m, q in monthly.items()}, parent(total))
    fails = verdict["reasons"]
    if not complete:
        fails.append("incomplete_months")
    for level in ("base", "stress"):
        r = ledger(total, "consensus", level)
        ref = ledger(total, "agree", level)
        a = total["consensus"]["costs"][level]
        b = total["agree"]["costs"][level]
        if r["net"] is None or ref["net"] is None or r["net"] <= ref["net"]:
            fails.append(level + ":vs_agree_net")
        if (
            a["net_per_ticket"] is None
            or b["net_per_ticket"] is None
            or a["net_per_ticket"] <= b["net_per_ticket"]
        ):
            fails.append(level + ":per_ticket")
        if (
            a["cost_share_pct"] is None
            or b["cost_share_pct"] is None
            or a["cost_share_pct"] >= b["cost_share_pct"]
        ):
            fails.append(level + ":cost_share")
        if (
            r["drawdown_pct"] is None
            or ref["drawdown_pct"] is None
            or r["drawdown_pct"] > ref["drawdown_pct"]
        ):
            fails.append(level + ":drawdown")
        if not a["without_best_week"] or (a["without_best_week"]["net"] or 0) <= 0:
            fails.append(level + ":ex_best_week")
    return {**verdict, "passed": not fails, "profit_verified": False, "promotion": False, "live": False}


def evaluate(p, model, receipt_hash, emit):
    q = data.receipt(p, receipt_hash)
    inventory = data.roster(p, q["inventory"])
    bundle = train.load(p, model, receipt_hash)
    out = data.ROOT / "holdout"
    out.mkdir(exist_ok=False)
    before = ds.save(
        out / "before.json",
        {
            "at": ds.ms(),
            "protocol": data.LOCK,
            "model": model,
            "receipt": receipt_hash,
            "test": q["holdout"],
            "fit": sorted(q["months"]),
        },
    )
    batches = []
    monthly = {}
    dates = {}
    for month in q["holdout"]:
        bars, gaps = data.month_prices(p, inventory, month, "primary")
        check(not gaps and len(bars) == q["minutes"][month], "holdout changed")
        batch = make_batch(bars, month, p, bundle)
        batches.append(batch)
        monthly[month] = analyze(batch)
        dates[month] = {
            "minutes_per_symbol": len(bars),
            "timestamps": len(batch[0]),
            "forecasts": len(batch[2]["truth"]),
        }
        emit("reconciled", month=month, **dates[month])
    pooled = ev.pool(batches)
    check((np.diff(pooled[0]) >= 240 * 60000).all(), "holdout order")
    with (out / "cashflows.jsonl").open("xb") as f:
        total = analyze(pooled, f)
    for level in ("base", "stress"):
        for name in p["arms"]:
            merged = ledger(total, name, level)
            for key in ("tickets", "groups", "gross", "net", "fee", "slip"):
                amount = sum((ledger(r, name, level)[key] or 0) for r in monthly.values())
                check(abs(amount - (merged[key] or 0)) < 1e-7, "period reconciliation")
    with (out / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **pooled[2])
    result = {
        "protocol": data.LOCK,
        "before": before,
        "model": model,
        "receipt": receipt_hash,
        "at": ds.ms(),
        "dates": dates,
        "omitted": q["gaps"],
        "monthly": monthly,
        "total": total,
        "signals": ds.digest(out / "predictions.npz"),
        "ledger": ds.digest(out / "cashflows.jsonl"),
        "gate": verdict(monthly, total, q["complete"]),
    }
    return ds.save(out / "result.json", result)
