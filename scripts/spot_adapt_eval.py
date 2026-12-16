"""Reprice adaptive vetoes at the same time, size and price as original Relay tickets."""

from __future__ import annotations

from datetime import UTC, datetime
from math import fsum

import numpy as np

from scripts import spot_adapt_fit as fit
from scripts import spot_adapt_policy as policy
from scripts import spot_quality_eval as baseline
from scripts import spot_quality_panel as panel
from scripts import spot_relay_eval as prior
from scripts.spot_model_store import require as check

LEVELS = baseline.LEVELS


def breakdown(original, kept):
    keys = (
        "time",
        "asset",
        "index",
        "entry_ms",
        "exit_ms",
        "units",
        "spent",
        "gross",
        "net",
        "slip",
        "fee",
    )
    before = {z["time"]: z for z in original}
    after = {z["time"]: z for z in kept}
    check(
        len(before) == len(original)
        and len(after) == len(kept)
        and after.keys() <= before.keys(),
        "unexpected ticket or duplicate",
    )
    for t, z in after.items():
        check(all(z[k] == before[t][k] for k in keys), "modified retained ticket")
    removed = [z for t, z in before.items() if t not in after]
    lost = fsum(z["net"] for z in removed)
    profit = fsum(z["net"] for z in removed if z["net"] > 0)
    avoided = -fsum(z["net"] for z in removed if z["net"] < 0)
    check(
        abs(fsum(z["net"] for z in kept) + lost - fsum(z["net"] for z in original))
        < 1e-8
        and abs(avoided - profit + lost) < 1e-8,
        "veto mispriced",
    )
    return {
        "skipped": len(removed),
        "would_win": sum(z["net"] > 0 for z in removed),
        "would_net": lost,
        "profit_missed": profit,
        "loss_avoided": avoided,
        "cost_saved": fsum(z["fee"] + z["slip"] for z in removed),
        "retained": len(after) / len(before) if before else None,
        "blocked": [{k: z[k] for k in ("time", "asset", "net")} for z in removed],
    }


def metrics(p, bundle, reference, mask=None):
    result, log, trace = baseline.metrics(p, bundle, reference, mask)
    t, paths, v = bundle
    # Both the old and the normalized gate receive only per-seed predictions.
    values = {
        k: v[k] for k in v if k.startswith(("quality_previous_", "quality_normalized_"))
    }
    votes, sizes = policy.signals(t, values)
    mask = np.ones(len(t), bool) if mask is None else mask
    times = t[mask]
    selected = paths[mask]
    ref_times = reference[0][mask]
    ref_paths = reference[1][mask]
    history = sizes[mask]
    check(len(times) == len(trace), "clock mismatch")
    base = np.zeros((len(trace), 8), bool)
    for i, z in enumerate(trace):
        base[i, z["flags"]["quality"]] = True
        z["history_count"] = int(history[i])
        z["extra_votes"] = {}
    result["gates"] = {}
    periods = np.array(
        [datetime.fromtimestamp(int(i) / 1000, UTC).strftime("%Y-%m") for i in times]
    )
    for key in policy.EXTRA:
        count = votes[key][mask]
        kept = policy.fixed.apply(base, count.ravel())
        check(not (kept & ~base).any(), "reopened rejected position")
        for i, z in enumerate(trace):
            z["flags"][key] = np.flatnonzero(kept[i]).tolist()
            z["extra_votes"][key] = count[i].tolist()
        result["gates"][key] = {
            "warm": int((history >= policy.MIN_HISTORY).sum()),
            "market_times": int((count >= 2).any(1).sum()),
            "hit_existing": int((base & ~kept).sum()),
        }
        result["filtered"][key] = {}
        result["books"][key] = {}
        for level in LEVELS:
            book, rows = baseline.clock.accounting(times, selected, kept, level)
            second = baseline.clock.accounting(ref_times, ref_paths, kept, level)
            check((book, rows) == second, "alternate prices or costs")
            result["books"][key][level] = book
            retained = [
                {
                    **z,
                    "asset": p["assets"][z["index"]],
                    "level": level,
                    "arm": key,
                    "veto_votes": int(count[i, k]),
                }
                for z, (i, k) in zip(rows, np.argwhere(kept), strict=True)
            ]
            check(all(z["veto_votes"] < 2 for z in retained), "veto failed")

            def matched(arm, level=level):
                return [z for z in log if z["arm"] == arm and z["level"] == level]

            review = breakdown(matched("relay"), retained)
            review["incremental"] = breakdown(matched("quality"), retained)
            check(
                review["incremental"]["skipped"]
                == result["gates"][key]["hit_existing"],
                "veto count mismatch",
            )
            result["filtered"][key][level] = review
            log.extend(retained)
            for month, tab in result["months"].items():
                span = periods == month
                tab.setdefault(key, {})[level] = baseline.clock.accounting(
                    times[span], selected[span], kept[span], level
                )[0]
            for field in ("tickets", "net", "fee", "gross", "slip", "wins"):
                check(
                    abs(
                        fsum(m[key][level][field] for m in result["months"].values())
                        - book[field]
                    )
                    < 1e-7,
                    "bad monthly ledger",
                )
    result["fixed_paired"] = result.pop("paired")
    result["fixed_proxy"] = result.pop("proxy")
    result["paired"] = {
        level: {
            other: baseline.paired(
                result["books"]["adapt"][level], result["books"][other][level]
            )
            for other in ("peer", "relay", "quality", "relative")
        }
        for level in LEVELS
    }
    # Score the sign against the traded instrument's own realised net, not a group proxy.
    ix = policy.fixed.TARGETS
    prediction = np.median(
        [values[f"quality_normalized_{k}"] for k in range(3)], axis=0
    ).reshape(-1, 8)[mask][:, ix]
    realized = policy.cost.after_cost(v["swing_truth"].reshape(-1, 8)[mask][:, ix])
    picks = base[:, ix]
    result["net_direction"] = {
        "all": float(((prediction > 0) == (realized > 0)).mean()),
        "existing_entries": float(
            ((prediction[picks] > 0) == (realized[picks] > 0)).mean()
        )
        if picks.any()
        else None,
        "always_cash": float((realized <= 0).mean()),
    }
    return result, log, trace


def checks(p, main, extra):
    check(
        p["primary"] == "adapt"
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
        main["books"]["adapt"]["base"]["tickets"]
        <= main["books"]["router"]["base"]["tickets"]
    ):
        failed.append("coverage")
    for level in LEVELS:
        for label, r in [("main", main), ("boundary", extra)]:
            prefix = label + ":" + level + ":"
            q = r["books"]["adapt"][level]
            if (
                q["net"] <= 0
                or (q["without_best_week"] or 0) <= 0
                or q["drawdown_pct"] > 2
            ):
                failed.append(prefix + "net_or_dd")
            if (r["filtered"]["adapt"][level]["retained"] or 0) < 0.70:
                failed.append(prefix + "overfilter")
            for k, d in r["paired"][level].items():
                if d["gain"] <= 0 or (d["excluding_strongest"] or 0) <= 0:
                    failed.append(prefix + "concentrated_vs_" + k)
        b = main["books"]["adapt"][level]
        if len(b["weekly"]) < 12:
            failed.append(level + ":weeks")
        if any(b["net"] <= main["books"][k][level]["net"] for k in p["controls"]):
            failed.append(level + ":controls")
        for month, arms in main["months"].items():
            m = arms["adapt"][level]
            if m["tickets"] < 30 or m["net"] <= 0 or m["drawdown_pct"] > 2:
                failed.append(level + ":" + month)
    return sorted(failed)


def evaluate():
    p, spec = fit.validated()
    torch = fit.train.prepare()
    _, prev, _ = fit.parent()
    _, parent_spec = fit.relay.validated()
    check(
        spec["data"] == prev["data"] == parent_spec["data"],
        "split or normalization drift",
    )
    state = prior.build(torch, parent_spec)
    old = fit.quality.nets(torch, prev)
    new = fit.nets(torch, spec)

    def extra(x):
        return policy.fields(
            policy.fixed.outputs(torch, old, x),
            policy.fixed.outputs(torch, new, x),
            prev["cuts_bp"],
        )

    ordinary, additional = panel.load(p, fit.archives, torch, state, extra)
    main, rows, trace = metrics(p, *ordinary)
    boundary, other, events = metrics(p, *panel.merge_for_history(ordinary, additional))
    main["failed"] = checks(p, main, boundary)
    main["screen_passed"] = not main["failed"]
    return (
        (main, rows, trace, ordinary[0][2]),
        (boundary, other, events, additional[0][2]),
    )
