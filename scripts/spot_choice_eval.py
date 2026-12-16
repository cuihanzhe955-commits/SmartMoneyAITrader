"""Closed-clock cash-vs-coin trial. New entry predictions and the old +4h reviews stay separate."""

from __future__ import annotations

from datetime import UTC, datetime
from math import fsum

import numpy as np

from scripts import spot_choice_fit as fit
from scripts import spot_choice_policy as policy
from scripts import spot_exitguard_eval as old
from scripts import spot_exitguard_ledger as ledger
from scripts import spot_quality_audit as audit
from scripts import spot_quality_eval as base
from scripts import spot_quality_panel as panel
from scripts.spot_model_store import require as check

LEVELS = old.LEVELS
grid = panel.grid


def metrics(p, reviews, bundle, reference, mask=None):
    t, paths, v = bundle
    views = policy.selection(t, paths, v)
    result, log, trace, raw = old.metrics(p, reviews, bundle, reference, mask)
    if mask is None:
        mask = np.ones(len(t), bool)
    else:
        t, paths = t[mask], paths[mask]
        reference = reference[0][mask], reference[1][mask]
    check(
        np.array_equal(t, reference[0])
        and np.array_equal(t, [z["time"] for z in trace]),
        "clock mismatch",
    )
    result["selection"] = {
        k: policy.funnel(z, mask, v["swing_truth"]) for k, z in views.items()
    }
    flags = {k: z["flags"][mask] for k, z in views.items()}
    check(
        [np.flatnonzero(row).tolist() for row in flags["spread"]]
        == [z["flags"]["spread"] for z in trace],
        "control changed",
    )
    chosen = flags["choice"]
    periods, votes = policy.previous.durations(chosen, raw)
    months = np.array(
        [datetime.fromtimestamp(int(s) / 1000, UTC).strftime("%Y-%m") for s in t]
    )
    for i, z in enumerate(trace):
        z["exit_votes"]["choice"] = int(votes[i])
    for arm in (*policy.ENTRY, *policy.EXITS):
        signal = flags[arm] if arm in policy.ENTRY else chosen
        hold = (
            periods
            if arm == "choice_guard"
            else np.full_like(
                periods, policy.EARLY if arm == "choice_four" else policy.FINAL
            )
        )
        books = result["books"][arm] = {}
        if arm in policy.EXITS:
            result["exit_effect"][arm] = {}
        for i, z in enumerate(trace):
            z["flags"][arm] = np.flatnonzero(signal[i]).tolist()
        view = views[arm if arm in policy.ENTRY else "choice"]
        pred, margin = view["pred"][mask], view["margin"][mask]
        for level, slip in LEVELS.items():
            b, rows = ledger.settle(t, paths, signal, slip, hold)
            ledger.verify(b, rows, *reference, signal, slip, hold)
            if arm in policy.ENTRY:
                control, control_rows = base.clock.accounting(t, paths, signal, level)
                check(len(rows) == len(control_rows), "control count changed")
                for key in (
                    "net",
                    "drawdown_pct",
                    "gross",
                    "fee",
                    "slip",
                    "wins",
                    "tickets",
                ):
                    audit.near(control[key], b[key])
            books[level] = b
            for z, (i, k) in zip(rows, np.argwhere(signal), strict=True):
                z.update(
                    arm=arm,
                    level=level,
                    asset=p["assets"][k],
                    predicted_bp=float(pred[i, k]),
                    risk_margin_bp=float(margin[i, k]),
                )
                check(
                    z["risk_margin_bp"] > 0 and view["allowed"][mask][i, k],
                    "rejected entry",
                )
                if arm == "choice_guard":
                    z.update(
                        review_ms=int(t[i]) + policy.EARLY * grid.MINUTE,
                        negative_votes=int(votes[i]),
                        continuation_bp=raw[:, i, k].tolist(),
                    )
                    check(z["review_ms"] < z["exit_ms"], "late review")
            if arm in policy.EXITS:
                entries = [
                    z for z in log if z["level"] == level and z["arm"] == "choice"
                ]
                effect = old.paired_detail(entries, rows)
                result["exit_effect"][arm][level] = effect
                audit.near(
                    effect["gain"], b["net"] - result["books"]["choice"][level]["net"]
                )
            log.extend(rows)
            for month, tab in result["months"].items():
                span = months == month
                tab.setdefault(arm, {})[level] = ledger.settle(
                    t[span], paths[span], signal[span], slip, hold[span]
                )[0]
            for field in ("tickets", "net", "fee", "gross", "slip", "wins"):
                audit.near(
                    fsum(m[arm][level][field] for m in result["months"].values()),
                    b[field],
                )
    result["primary"] = "choice"
    result["choice_paired"] = {
        level: {
            k: base.paired(result["books"]["choice"][level], result["books"][k][level])
            for k in ("peer", "spread", "solo", "choice_blend")
        }
        for level in LEVELS
    }
    return result, log, trace, raw


def checks(p, main, extra):
    check(
        p["primary"] == "choice"
        and p["comparison"] == "spread"
        and p["controls"] == [k for k in policy.NAMES if k != "choice"],
        "comparison drift",
    )
    failed = []
    for level in LEVELS:
        for sample, r in (("main", main), ("boundary", extra)):
            label = sample + ":" + level + ":"
            b = r["books"]["choice"][level]
            if (
                b["net"] <= 0
                or (b["without_best_week"] or 0) <= 0
                or b["drawdown_pct"] > 2
            ):
                failed.append(label + "net_or_dd")
            for k in ("peer", "spread", "solo"):
                z = r["choice_paired"][level][k]
                if z["gain"] <= 0 or (z["excluding_strongest"] or 0) <= 0:
                    failed.append(label + "concentrated_vs_" + k)
        b = main["books"]["choice"][level]
        if b["tickets"] <= main["books"]["spread"][level]["tickets"]:
            failed.append(level + ":coverage")
        if len(b["weekly"]) < 12:
            failed.append(level + ":weeks")
        for month, by_arm in main["months"].items():
            b = by_arm["choice"][level]
            if b["tickets"] < 30 or b["net"] <= 0 or b["drawdown_pct"] > 2:
                failed.append(level + ":" + month)
    return sorted(failed)


def score_panel(p, ordinary, additional, reviews):
    check(
        len(reviews.by_time) == len(ordinary[0][0]) + len(additional[0][0]),
        "review coverage",
    )
    first = metrics(p, reviews, *ordinary)
    second = metrics(p, reviews, *panel.merge_for_history(ordinary, additional))
    first[0]["failed"] = checks(p, first[0], second[0])
    first[0]["screen_passed"] = not first[0]["failed"]

    def package(result, sample):
        details, log, trace, raw = result
        return (
            details,
            log,
            trace,
            sample[0][2],
            {
                "entry_decision_ms": sample[0][0],
                "review_ms": sample[0][0] + policy.EARLY * grid.MINUTE,
                "members": raw,
            },
        )

    return package(first, ordinary), package(second, additional)


def evaluate():
    p, spec = fit.validated()
    torch = fit.train.prepare()
    _, exit_spec, _ = fit.parent()
    _, adapt, _ = fit.prior.parent()
    _, quality, _ = fit.adapt.parent()
    _, relay = fit.relay.validated()
    check(
        quality["data"] == adapt["data"] == relay["data"] == spec["data"]
        and exit_spec["data"]["norm"] == relay["data"]["norm"],
        "normalization drift",
    )
    state = old.previous.prior.build(torch, relay)
    origin = fit.quality.nets(torch, quality)
    scaled = fit.adapt.nets(torch, adapt)
    previous_exit = fit.prior.nets(torch, exit_spec)
    fresh = fit.nets(torch, spec)

    def extra(x):
        controls = policy.previous.old
        base_fields = controls.fields(
            controls.fixed.outputs(torch, origin, x),
            controls.fixed.outputs(torch, scaled, x),
            quality["cuts_bp"],
        )
        return base_fields | policy.fields(fit.predict(torch, fresh, x))

    files = fit.archives.inventory(p)
    output = {}
    for group, assets in p["groups"].items():
        local = {
            **p,
            "assets": assets,
            "targets": [x for x in assets if x in p["targets"]],
        }
        reviews = old.Reviews(local, torch, previous_exit, state[-1])
        view = fit.archives.Panel(p, files, group, reviews)
        ordinary, additional = panel.load(local, view, torch, state, extra)
        output[group] = score_panel(local, ordinary, additional, reviews)
        print("reconciled cohort", group, flush=True)
        del ordinary, additional, view, reviews
    return output
