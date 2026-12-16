"""Paired historical screening: a veto can only skip a parent trade, never backfill it."""

from __future__ import annotations

from datetime import UTC, datetime
from math import fsum

import numpy as np

from scripts import spot_clock_router as clock
from scripts import spot_model_store as store
from scripts import spot_quality_fit as fit
from scripts import spot_quality_panel as panel
from scripts import spot_quality_policy as policy
from scripts import spot_relay_eval as prior

check = store.require
LEVELS = ("base", "stress")


def paired(candidate, baseline):
    weeks = set(candidate["weekly"]) | set(baseline["weekly"])
    differences = [
        candidate["weekly"].get(w, 0) - baseline["weekly"].get(w, 0)
        for w in sorted(weeks)
    ]
    total = fsum(differences)
    check(
        abs(total - candidate["net"] + baseline["net"]) < 1e-7,
        "weekly attribution mismatch",
    )
    return {
        "gain": total,
        "excluding_strongest": total - max(differences) if len(weeks) > 1 else None,
        "same_cut": clock.aligned(candidate, baseline),
    }


def metrics(p, bundle, reference, mask=None):
    controls, _, trace = prior.compare(p, bundle, reference)
    t, paths, v = bundle
    primary = mask is None
    if primary:
        mask = np.ones(len(t), dtype=bool)
    check(
        mask.shape == t.shape and mask.dtype == bool and mask.any(), "wrong sample mask"
    )
    first = t[mask]
    selected = paths[mask]
    # The vote is computed from closed-bar neural outputs before looking at any realized returns.
    votes = v["quality_votes"].reshape(-1, 8)[mask].ravel()
    probed = [trace[i] for i in np.flatnonzero(mask)]
    signal = {k: np.zeros((len(probed), 8), bool) for k in policy.parent.NAMES}
    for i, row in enumerate(probed):
        check(row["time"] == first[i], "signal clock drift")
        for key, flags in signal.items():
            flags[i, row["flags"][key]] = True
    for key, parent in policy.PAIRS.items():
        flags = signal[key] = policy.apply(signal[parent], votes)
        check(not (flags & ~signal[parent]).any(), "veto manufactured a ticket")
        for i, row in enumerate(probed):
            row["flags"][key] = np.flatnonzero(flags[i]).tolist()
            row["votes_by_coin"] = votes[i * 8 : i * 8 + 8].tolist()
    books = {}
    logs = []
    for key, flags in signal.items():
        books[key] = {}
        for level in LEVELS:
            b, rows = clock.accounting(first, selected, flags, level)
            independent = clock.accounting(
                reference[0][mask], reference[1][mask], flags, level
            )
            check(
                store.encode([b, rows]) == store.encode(independent),
                "independent ledger mismatch",
            )
            if primary and key in controls:
                check(controls[key]["books"][level] == b, "known model drift")
            books[key][level] = b
            for z, (i, k) in zip(rows, np.argwhere(flags), strict=True):
                logs.append(
                    {
                        **z,
                        "asset": p["assets"][k],
                        "arm": key,
                        "level": level,
                        "veto_votes": int(votes[8 * i + k]),
                    }
                )
    veto = {}
    for key, parent in policy.PAIRS.items():
        veto[key] = {}
        for level in LEVELS:

            def group(arm, level=level):
                return {
                    z["time"]: z
                    for z in logs
                    if z["arm"] == arm and z["level"] == level
                }

            original, kept = group(parent), group(key)
            for time, z in kept.items():
                other = original[time]
                check(
                    all(
                        z[k] == other[k]
                        for k in (
                            "index",
                            "spent",
                            "net",
                            "exit_ms",
                            "entry_ms",
                            "units",
                            "fee",
                            "slip",
                        )
                    )
                    and z["veto_votes"] < 2,
                    "changed accepted trade",
                )
            removed = [v for t0, v in original.items() if t0 not in kept]
            foregone = fsum(v["net"] for v in removed)
            check(
                all(z["veto_votes"] >= 2 for z in removed)
                and abs(
                    books[key][level]["net"] + foregone - books[parent][level]["net"]
                )
                < 1e-7,
                "veto does not reconcile",
            )
            veto[key][level] = {
                "skipped": len(removed),
                "would_win": sum(z["net"] > 0 for z in removed),
                "would_net": foregone,
                "cost_saved": fsum(z["fee"] + z["slip"] for z in removed),
                "retained": len(kept) / len(original) if original else None,
            }
    months = {}
    labels = np.array(
        [datetime.fromtimestamp(int(i) / 1000, UTC).strftime("%Y-%m") for i in first]
    )
    for m in p["months"] if primary else p["months"][1:]:
        span = labels == m
        check(span.any(), "empty month")
        months[m] = {
            k: {
                level: clock.accounting(
                    first[span], selected[span], flags[span], level
                )[0]
                for level in LEVELS
            }
            for k, flags in signal.items()
        }
    for k in books:
        for level in LEVELS:
            for key in ("tickets", "net", "gross", "fee", "slip", "wins"):
                check(
                    abs(
                        fsum(m[k][level][key] for m in months.values())
                        - books[k][level][key]
                    )
                    < 1e-7,
                    "monthly attribution",
                )
    comparisons = {
        level: {
            k: paired(books["quality"][level], books[k][level])
            for k in ("relay", "peer")
        }
        for level in LEVELS
    }
    # Forecast skill is reported against the group-adjusted training target, never booked as cash.
    truth = policy.cost.after_cost(policy.objective(v["swing_truth"])).reshape(-1, 8)[
        mask
    ][:, policy.TARGETS]
    predicted = v["quality_edge"].reshape(-1, 8)[mask][:, policy.TARGETS]
    stats = {
        "net_sign_hit": float(((predicted > 0) == (truth > 0)).mean()),
        "mae_bp": float(np.abs(predicted - truth).mean()),
        "mean_error_bp": float((predicted - truth).mean()),
    }
    result = {
        "decisions": len(first),
        "books": books,
        "months": months,
        "filtered": veto,
        "paired": comparisons,
        "proxy": stats,
        "execution": "none",
        "promotion": False,
        "reconciled": True,
    }
    if primary:
        result["entry_forecast"] = {
            k: {m: controls[k][m] for m in ("direction", "mae_bp")}
            for k in ("relay", "router")
        }
    return result, logs, probed


def checks(p, main, extra):
    check(
        p["primary"] == "quality"
        and p["comparison"] == "relay"
        and tuple(p["controls"]) == policy.NAMES[:-1],
        "pre-registration changed",
    )
    failed = []
    base = main["entry_forecast"]
    if (
        base["relay"]["direction"] <= base["router"]["direction"]
        or base["relay"]["mae_bp"] >= base["router"]["mae_bp"]
    ):
        failed.append("parent_forecast")
    if (
        main["books"]["quality"]["base"]["tickets"]
        <= main["books"]["router"]["base"]["tickets"]
    ):
        failed.append("coverage")
    for level in LEVELS:
        for label, r in [("main", main), ("boundary", extra)]:
            prefix = label + ":" + level + ":"
            q = r["books"]["quality"][level]
            if (
                q["net"] <= 0
                or (q["without_best_week"] or 0) <= 0
                or q["drawdown_pct"] > 2
            ):
                failed.append(prefix + "net_or_dd")
            if (r["filtered"]["quality"][level]["retained"] or 0) < 0.70:
                failed.append(prefix + "overfilter")
            for k, d in r["paired"][level].items():
                if d["gain"] <= 0 or (d["excluding_strongest"] or 0) <= 0:
                    failed.append(prefix + "concentrated_vs_" + k)
        b = main["books"]["quality"][level]
        if len(b["weekly"]) < 12:
            failed.append(level + ":weeks")
        if any(b["net"] <= main["books"][k][level]["net"] for k in p["controls"]):
            failed.append(level + ":controls")
        for month, arms in main["months"].items():
            m = arms["quality"][level]
            if m["tickets"] < 30 or m["net"] <= 0 or m["drawdown_pct"] > 2:
                failed.append(level + ":" + month)
    return sorted(failed)


def evaluate():
    p, spec = fit.validated()
    torch = fit.train.prepare()
    _, old, _ = fit.parent()
    check(spec["data"] == old["data"], "different training splits")
    state = prior.build(torch, old)
    nets = fit.nets(torch, spec)

    def extra(x):
        return policy.decision_fields(policy.outputs(torch, nets, x), spec["cuts_bp"])

    ordinary, additional = panel.load(p, fit.archives, torch, state, extra)
    main, rows, trace = metrics(p, *ordinary)
    boundary, other, events = metrics(p, *panel.merge_for_history(ordinary, additional))
    main["failed"] = checks(p, main, boundary)
    main["screen_passed"] = not main["failed"]
    return (
        (main, rows, trace, ordinary[0][2]),
        (boundary, other, events, additional[0][2]),
    )
