"""Matched controls on identical decision points. Models see only the known history."""

from datetime import UTC, datetime
from math import fsum

import numpy as np

from scripts import spot_choice_eval as cash
from scripts import spot_choice_policy as policy
from scripts import spot_factor_archives as archives
from scripts import spot_factor_fit as fit
from scripts.spot_model_store import require as check

PREFIX = "quality_factor_"
BASELINES = ("peer", "spread", "solo", "choice", "choice_blend")
LEVELS = cash.LEVELS


def forecast_fields(values):
    return {PREFIX + k: values[k] for k in policy.FIELDS}


def select(t, paths, v):
    raw = v[PREFIX + "pred"].reshape(-1, 8)
    debit, _ = policy.spread.anchor.history_check(t, raw, paths)
    return policy.choose(
        t,
        {k: v[k] for k in policy.SAFETY},
        raw - debit[:, None],
        *(v[PREFIX + k].reshape(-1, 8) for k in policy.FIELDS[1:]),
    )


def attribution(view, mask, v):
    values = v["swing_truth"].reshape(-1, 8)[mask][:, fit.model.TARGETS]
    pred = view["pred"][mask][:, fit.model.TARGETS]
    actual = policy.spread.tide.after_cost(values)
    expected = policy.spread.tide.after_cost(pred)
    average = actual.mean(1)
    common = expected.mean(1)
    residual = actual - average[:, None]
    excess = expected - common[:, None]
    flags = view["flags"][mask][:, fit.model.TARGETS]
    return {
        "market_mae_bp": float(np.abs(common - average).mean()),
        "market_sign_accuracy": float(((common > 0) == (average > 0)).mean()),
        "always_cash_sign_accuracy": float((average <= 0).mean()),
        "relative_mae_bp": float(np.abs(excess - residual).mean()),
        "zero_relative_mae_bp": float(np.abs(residual).mean()),
        "active_market_bp": float(average[flags.any(1)].sum()),
        "active_relative_bp": float(residual[flags].sum()),
        "active_total_bp": float(actual[flags].sum()),
    }


def score(p, reviews, bundle, reference, mask=None):
    result, rows, trace, votes = cash.metrics(p, reviews, bundle, reference, mask)
    t, paths, v = bundle
    new = select(t, paths, v)
    old = policy.selection(t, paths, v)["choice"]
    if mask is None:
        mask = np.ones(len(t), bool)
    result["selection"]["factor"] = policy.funnel(new, mask, v["swing_truth"])
    result["attribution"] = {
        k: attribution(c, mask, v) for k, c in (("choice", old), ("factor", new))
    }
    t, paths = t[mask], paths[mask]
    signal = new["flags"][mask]
    check(
        np.array_equal(t, reference[0][mask]) and len(trace) == len(t),
        "unmatched slots",
    )
    for i, item in enumerate(trace):
        item["flags"]["factor"] = np.flatnonzero(signal[i]).tolist()
        check(
            item["flags"]["choice"] == np.flatnonzero(old["flags"][mask][i]).tolist(),
            "cash control drift",
        )
    period = np.full_like(t, policy.FINAL)
    months = np.asarray(
        [datetime.fromtimestamp(int(z) / 1000, UTC).strftime("%Y-%m") for z in t]
    )
    result["books"]["factor"] = {}
    result["factor_paired"] = {}
    for level, slip in LEVELS.items():
        book, log = cash.ledger.settle(t, paths, signal, slip, period)
        cash.ledger.verify(book, log, t, reference[1][mask], signal, slip, period)
        other, control = cash.base.clock.accounting(t, paths, signal, level)
        check(len(log) == len(control), "entry count")
        fields = ("net", "gross", "fee", "slip", "wins", "tickets")
        for key in (*fields, "drawdown_pct"):
            cash.audit.near(book[key], other[key])
        for z, (i, k) in zip(log, np.argwhere(signal), strict=True):
            z.update(
                arm="factor",
                level=level,
                asset=p["assets"][k],
                predicted_bp=float(new["pred"][mask][i, k]),
                risk_margin_bp=float(new["margin"][mask][i, k]),
            )
            check(
                z["risk_margin_bp"] > 0 and new["allowed"][mask][i, k], "rejected trade"
            )
        for m, table in result["months"].items():
            cut = months == m
            table.setdefault("factor", {})[level] = cash.ledger.settle(
                t[cut], paths[cut], signal[cut], slip, period[cut]
            )[0]
        for key in fields:
            cash.audit.near(
                book[key],
                fsum(tab["factor"][level][key] for tab in result["months"].values()),
            )
        rows.extend(log)
        result["books"]["factor"][level] = book
        result["factor_paired"][level] = {
            name: cash.base.paired(book, result["books"][name][level])
            for name in BASELINES
        }
        if level == "base":
            cash.audit.near(
                result["attribution"]["factor"]["active_total_bp"] * 25 / 1e4,
                book["net"],
            )
    result["primary"] = "factor"
    return result, rows, trace, votes


def failures(main, boundary):
    failed = []
    for level in LEVELS:
        for label, trial in (("main", main), ("boundary", boundary)):
            tag = label + ":" + level + ":"
            b = trial["books"]["factor"][level]
            if (
                b["net"] <= 0
                or (b["without_best_week"] or 0) <= 0
                or b["drawdown_pct"] > 2
            ):
                failed.append(tag + "net_or_dd")
            for arm in ("peer", "spread", "solo", "choice"):
                pair = trial["factor_paired"][level][arm]
                if pair["gain"] <= 0 or (pair["excluding_strongest"] or 0) <= 0:
                    failed.append(tag + "concentrated_vs_" + arm)
        primary = main["books"]["factor"][level]
        if primary["tickets"] <= max(
            main["books"][a][level]["tickets"] for a in ("spread", "choice")
        ):
            failed.append(level + ":coverage")
        if len(primary["weekly"]) < 12:
            failed.append(level + ":weeks")
        for month in fit.archives.MONTHS:
            b = main["months"][month]["factor"][level]
            if b["tickets"] < 30 or b["net"] <= 0 or b["drawdown_pct"] > 2:
                failed.append(level + ":" + month)
    return sorted(failed)


def combined(p, ordinary, additional, reviews):
    check(
        len(reviews.by_time) == len(ordinary[0][0]) + len(additional[0][0]),
        "incomplete reviews",
    )
    first = score(p, reviews, *ordinary)
    second = score(p, reviews, *cash.panel.merge_for_history(ordinary, additional))
    first[0]["failed"] = failures(first[0], second[0])
    first[0]["screen_passed"] = not first[0]["failed"]

    def pack(output, sample):
        r, rows, trace, votes = output
        t = sample[0][0]
        return (
            r,
            rows,
            trace,
            sample[0][2],
            {
                "entry_decision_ms": t,
                "review_ms": t + policy.EARLY * cash.grid.MINUTE,
                "members": votes,
            },
        )

    return pack(first, ordinary), pack(second, additional)


def evaluate(p, spec, files):
    baseline = fit.cash
    torch = fit.train.prepare()
    _, reference, _ = fit.parent()
    _, exit_spec, _ = baseline.parent()
    _, adapt, _ = baseline.prior.parent()
    _, quality, _ = baseline.adapt.parent()
    _, relay = baseline.relay.validated()
    check(
        quality["data"]
        == adapt["data"]
        == relay["data"]
        == reference["data"]
        == spec["data"]
        and exit_spec["data"]["norm"] == relay["data"]["norm"],
        "normalization drift",
    )
    state = cash.old.previous.prior.build(torch, relay)
    origin = baseline.quality.nets(torch, quality)
    scaled = baseline.adapt.nets(torch, adapt)
    exit_models = baseline.prior.nets(torch, exit_spec)
    prior = baseline.nets(torch, reference)
    fresh = fit.nets(torch, spec)

    def extra(x):
        controls = policy.previous.old
        initial = controls.fields(
            controls.fixed.outputs(torch, origin, x),
            controls.fixed.outputs(torch, scaled, x),
            quality["cuts_bp"],
        )
        return (
            initial
            | policy.fields(baseline.predict(torch, prior, x))
            | forecast_fields(fit.predict(torch, fresh, x))
        )

    for group, assets in p["groups"].items():
        local = dict(p, assets=assets, targets=[s for s in assets if s in p["targets"]])
        reviews = cash.old.Reviews(local, torch, exit_models, state[-1])
        view = archives.Panel(p, group, reviews, files)
        normal, aux = cash.panel.load(local, view, torch, state, extra)
        yield group, combined(local, normal, aux, reviews)
        del normal, aux, view, reviews
