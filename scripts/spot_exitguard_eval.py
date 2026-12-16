"""One additional decision at +4h, separate from the 13 immutable entry controls."""

from __future__ import annotations

from datetime import UTC, datetime
from math import fsum

import numpy as np

from scripts import spot_adapt_eval as previous
from scripts import spot_exitguard_fit as fit
from scripts import spot_exitguard_ledger as ledger
from scripts import spot_exitguard_policy as policy
from scripts import spot_quality_audit as audit
from scripts import spot_quality_eval as base
from scripts import spot_quality_panel as panel
from scripts.spot_model_store import require as check

grid = panel.grid
LEVELS = audit.LEVELS


class Reviews:
    """The +4h forecasts are never part of the entry tensor."""

    def __init__(self, p, torch, nets, norm):
        self.p = p
        self.torch = torch
        self.nets = nets
        self.norm = norm
        self.last = None
        self.by_time = {}

    def score(self, bars, tape, ix, origin):
        x = policy.features(bars, tape, ix - 1, self.norm, origin)
        outputs = policy.old.fixed.outputs(self.torch, self.nets, x)
        check(
            outputs.shape == (3, len(ix), 8) and np.isfinite(outputs).all(),
            "missing review forecasts",
        )
        for i, t in enumerate(origin + ix * grid.MINUTE):
            check(int(t) not in self.by_time, "duplicate review")
            self.by_time[int(t)] = outputs[:, i].copy()

    def __call__(self, unit, bars, tape):
        start, ix = previous.prior.offsets(self.p, unit, len(bars))
        self.score(bars, tape, ix, start)
        if self.last is not None:
            old, flow, left, end = self.last
            joint, origin = grid.bridge(old, bars, left, start)
            past, _ = grid.bridge(flow, tape, left, start)
            boundary = grid.boundaries(origin, end, start + int(ix[0]) * grid.MINUTE)
            self.score(joint, past, boundary, origin)
        self.last = (bars, tape, start, int(start + ix[-1] * grid.MINUTE))

    def collect(self, times):
        return np.stack([self.by_time[int(t)] for t in times], axis=1)


def paired_detail(parent_rows, new_rows):
    check(len(parent_rows) == len(new_rows), "entry count changed")
    stat = {
        "early": 0,
        "would_win": 0,
        "turned_loss": 0,
        "rescued": 0,
        "shortened_losers": 0,
    }
    increments = []
    for a, b in zip(parent_rows, new_rows, strict=True):
        check(
            all(
                a[k] == b[k]
                for k in ("time", "entry_ms", "asset", "index", "week", "level")
            ),
            "replaced position",
        )
        for k in ("entry", "units", "spent"):
            audit.near(a[k], b[k])
        if b["hold_minutes"] == policy.FINAL:
            audit.near(a["net"], b["net"])
            continue
        check(b["hold_minutes"] == policy.EARLY, "unplanned exit")
        stat["early"] += 1
        stat["would_win"] += int(a["net"] > 0)
        stat["turned_loss"] += int(a["net"] > 0 >= b["net"])
        stat["rescued"] += int(a["net"] <= 0 < b["net"])
        stat["shortened_losers"] += int(a["net"] < 0)
        increments.append(b["net"] - a["net"])
    stat.update(
        benefit=fsum(max(v, 0.0) for v in increments),
        sacrifice=-fsum(min(v, 0.0) for v in increments),
        gain=fsum(increments),
        blocked_entries=0,
    )
    return stat


def metrics(p, reviews, bundle, reference, mask=None):
    # Entry control has no access to the separate review forecasts.
    result, log, trace = previous.metrics(p, bundle, reference, mask)
    t, paths, _ = bundle
    if mask is not None:
        t, paths = t[mask], paths[mask]
        reference = reference[0][mask], reference[1][mask]
    check(
        np.array_equal(t, reference[0])
        and np.array_equal(t, [r["time"] for r in trace]),
        "entry calendar changed",
    )
    raw = reviews.collect(t)
    result["exit_effect"] = {}
    result["exit_paired"] = {}
    months = np.array(
        [datetime.fromtimestamp(int(s) / 1000, UTC).strftime("%Y-%m") for s in t]
    )
    for i, z in enumerate(trace):
        z["review_ms"] = int(t[i]) + policy.EARLY * grid.MINUTE
        z["exit_votes"] = {}
    for parent in policy.PARENTS:
        flags = np.zeros((len(t), 8), bool)
        for i, z in enumerate(trace):
            flags[i, z["flags"][parent]] = True
        periods, votes = policy.durations(flags, raw)
        for i, z in enumerate(trace):
            z["exit_votes"][parent] = int(votes[i])
        for mode, holding in (
            ("four", np.full_like(periods, policy.EARLY)),
            ("guard", periods),
        ):
            arm = parent + "_" + mode
            books = result["books"][arm] = {}
            result["exit_effect"][arm] = {}
            for i, z in enumerate(trace):
                z["flags"][arm] = list(z["flags"][parent])
            for level, slip in LEVELS.items():
                b, rows = ledger.settle(t, paths, flags, slip, holding)
                ledger.verify(b, rows, *reference, flags, slip, holding)
                books[level] = b
                entries = [z for z in log if z["level"] == level and z["arm"] == parent]
                for z, (i, k) in zip(rows, np.argwhere(flags), strict=True):
                    z.update(
                        arm=arm,
                        level=level,
                        asset=p["assets"][k],
                        review_ms=int(t[i]) + policy.EARLY * grid.MINUTE,
                        negative_votes=int(votes[i]),
                        continuation_bp=raw[:, i, k].tolist(),
                    )
                    check(
                        z["review_ms"] < z["exit_ms"], "decision did not precede fill"
                    )
                effect = paired_detail(entries, rows)
                result["exit_effect"][arm][level] = effect
                audit.near(
                    effect["gain"], b["net"] - result["books"][parent][level]["net"]
                )
                log.extend(rows)
                for month, by_arm in result["months"].items():
                    span = months == month
                    by_arm.setdefault(arm, {})[level] = ledger.settle(
                        t[span], paths[span], flags[span], slip, holding[span]
                    )[0]
                for field in ("tickets", "net", "fee", "gross", "slip", "wins"):
                    audit.near(
                        fsum(m[arm][level][field] for m in result["months"].values()),
                        b[field],
                    )
        arm = parent + "_guard"
        result["exit_paired"][arm] = {
            level: {
                k: base.paired(result["books"][arm][level], result["books"][k][level])
                for k in dict.fromkeys((parent, parent + "_four", "peer"))
            }
            for level in LEVELS
        }
    result["primary"] = "spread_guard"
    result["assets"] = p["assets"]
    result["review_contract"] = {
        "review_minutes": policy.EARLY,
        "fixed_minutes": policy.FINAL,
        "fill_lag_minutes": 1,
        "no_reentry": True,
    }
    return result, log, trace, raw


def checks(p, main, extra):
    check(
        p["primary"] == "spread_guard"
        and p["comparison"] == "spread"
        and p["controls"] == [k for k in policy.NAMES if k != "spread_guard"],
        "changed comparison",
    )
    arm = p["primary"]
    failed = []
    for level in LEVELS:
        for name, r in (("main", main), ("boundary", extra)):
            why = name + ":" + level + ":"
            b = r["books"][arm][level]
            if (
                b["net"] <= 0
                or (b["without_best_week"] or 0) <= 0
                or b["drawdown_pct"] > 2
            ):
                failed.append(why + "net_or_dd")
            for other, z in r["exit_paired"][arm][level].items():
                if z["gain"] <= 0 or (z["excluding_strongest"] or 0) <= 0:
                    failed.append(why + "concentrated_vs_" + other)
        if len(main["books"][arm][level]["weekly"]) < 12:
            failed.append(level + ":weeks")
        for month, by_arm in main["months"].items():
            b = by_arm[arm][level]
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
    _, adapt, _ = fit.parent()
    _, quality, _ = fit.adapt.parent()
    _, relay = fit.relay.validated()
    check(
        quality["data"] == adapt["data"] == relay["data"]
        and spec["data"]["norm"] == relay["data"]["norm"],
        "normalization drift",
    )
    state = previous.prior.build(torch, relay)
    old = fit.quality.nets(torch, quality)
    scaled = fit.adapt.nets(torch, adapt)
    fresh = fit.nets(torch, spec)

    def extra(x):
        return policy.old.fields(
            policy.old.fixed.outputs(torch, old, x),
            policy.old.fixed.outputs(torch, scaled, x),
            quality["cuts_bp"],
        )

    files = fit.archives.inventory(p)
    output = {}
    for group, assets in p["groups"].items():
        local = {
            **p,
            "assets": assets,
            "targets": [x for x in assets if x in p["targets"]],
        }
        reviews = Reviews(local, torch, fresh, state[-1])
        view = fit.archives.Panel(p, files, group, reviews)
        ordinary, additional = panel.load(local, view, torch, state, extra)
        output[group] = score_panel(local, ordinary, additional, reviews)
        print("reconciled cohort", group, flush=True)
        del ordinary, additional, view, reviews
    return output
