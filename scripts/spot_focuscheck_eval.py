"""An isolated sixth arm with five frozen controls and identical completed-window clocks."""

from datetime import UTC, datetime
from math import fsum

import numpy as np

from scripts import spot_choice_eval as cash
from scripts import spot_choice_policy as policy
from scripts import spot_conditional_eval as prior
from scripts import spot_focusnet_archives as archives
from scripts import spot_focusnet_fit as fit
from scripts import spot_pickbias_overlay as guard
from scripts import spot_stress_readout as audit
from scripts.spot_model_store import require as check

PREFIX = "quality_focusnet_"
PRIMARY = "focusnet"
SHADOW = "residual_guard"
ARMS = (*audit.ARMS, "conditional", SHADOW, PRIMARY)
PEERS = (*ARMS[:-1], "peer", "solo")
LEVELS = cash.LEVELS


def fields(raw):
    return {PREFIX + k: raw[k] for k in (*policy.FIELDS, "market_up")}


def view(t, paths, v):
    # Re-use the unmodified Conditional selector; only the network's predictions differ.
    inputs = {k: v[k] for k in policy.SAFETY}
    inputs.update({prior.PREFIX + k: v[PREFIX + k] for k in policy.FIELDS})
    return prior.select(t, paths, inputs)


def augment(p, output, bundle, reference, mask):
    t, paths, v = bundle
    result, logs, trace, _values, _reviews = output
    check(
        len(trace) == int(mask.sum()) and np.array_equal(t[mask], reference[0][mask]),
        "paired clocks",
    )
    choices = policy.selection(t, paths, v)
    views = {k: choices[k] for k in ("spread", "choice")}
    views["factor"] = prior.control.select(t, paths, v)
    original = views["conditional"] = prior.select(t, paths, v)
    views[SHADOW] = guard.filter_view(t, v, original)
    candidate = views[PRIMARY] = view(t, paths, v)
    for arm in ("conditional", PRIMARY):
        check(not (views[arm]["flags"] & ~views[arm]["allowed"]).any(), "unsafe order")
    for k, a in views.items():
        for item, flags in zip(trace, a["flags"][mask], strict=True):
            chosen = np.flatnonzero(flags).tolist()
            if k in (SHADOW, PRIMARY):
                item["flags"][k] = chosen
            else:
                check(item["flags"][k] == chosen, "frozen control drift")
    for item, dx, n in zip(
        trace, views[SHADOW]["debits"][mask], views[SHADOW]["counts"][mask], strict=True
    ):
        item["residual_guard_bp"] = float(dx)
        item["matured_selected_count"] = int(n)
    y = v["swing_truth"].reshape(-1, 8)
    result["matched_error"] = guard.paired(
        y, views, mask, baseline="conditional", candidate=PRIMARY
    )
    result["selection"][PRIMARY] = policy.funnel(candidate, mask, v["swing_truth"])
    result["attribution"][PRIMARY] = prior.control.attribution(candidate, mask, v)
    actual = policy.spread.tide.after_cost(y[mask][:, fit.model.TARGETS]).mean(1)
    result["focus_direction"] = prior.directional(
        v[PREFIX + "market_up"].reshape(-1, 8)[mask], actual
    )
    result["primary"] = PRIMARY
    result["focus_paired"] = {}
    result["guard_excluded"] = {}
    result["books"][PRIMARY] = {}
    result["books"][SHADOW] = {}
    period = np.full_like(t[mask], policy.FINAL)
    months = np.asarray(
        [datetime.fromtimestamp(int(z) / 1000, UTC).strftime("%Y-%m") for z in t[mask]]
    )
    for level, slip in LEVELS.items():
        for arm in (SHADOW, PRIMARY):
            a = views[arm]
            flags = a["flags"][mask]
            book, log = cash.ledger.settle(t[mask], paths[mask], flags, slip, period)
            cash.ledger.verify(
                book, log, t[mask], reference[1][mask], flags, slip, period
            )
            other, rows = cash.base.clock.accounting(t[mask], paths[mask], flags, level)
            check(len(log) == len(rows), "entry count differs")
            for key in (
                "net",
                "gross",
                "fee",
                "slip",
                "wins",
                "tickets",
                "drawdown_pct",
            ):
                audit.near(book[key], other[key])
            for ticket, (i, k) in zip(log, np.argwhere(flags), strict=True):
                ticket.update(
                    arm=arm,
                    level=level,
                    asset=p["assets"][k],
                    predicted_bp=float(a["pred"][mask][i, k]),
                    risk_margin_bp=float(a["margin"][mask][i, k]),
                )
                check(
                    ticket["risk_margin_bp"] > 0 and a["safe"][mask][i, k],
                    "unfunded risk",
                )
            if arm == SHADOW:
                baseline = [
                    x for x in logs if x["arm"] == "conditional" and x["level"] == level
                ]
                result["guard_excluded"][level] = rejections(baseline, log)
            logs.extend(log)
            result["books"][arm][level] = book
            for m, table in result["months"].items():
                cut = months == m
                table.setdefault(arm, {})[level] = cash.ledger.settle(
                    t[mask][cut], paths[mask][cut], flags[cut], slip, period[cut]
                )[0]
            for key in ("net", "gross", "fee", "slip", "wins", "tickets"):
                audit.near(
                    book[key],
                    fsum(tab[arm][level][key] for tab in result["months"].values()),
                )
        result["focus_paired"][level] = {
            k: cash.base.paired(
                result["books"][PRIMARY][level], result["books"][k][level]
            )
            for k in PEERS
        }
    audit.near(
        result["attribution"][PRIMARY]["active_total_bp"] * 25 / 1e4,
        result["books"][PRIMARY]["base"]["net"],
    )
    for key in ARMS:
        data = result["books"][key]
        data["exclusions"] = audit.paired_weeks(
            data["base"]["weekly"], data["stress"]["weekly"]
        )
        check(
            result["matched_error"]["own_entries"][key]["count"]
            == data["base"]["tickets"],
            "unmatched evaluation",
        )
    return output


def rejections(old, new):
    def key(t):
        return (t["time"], t["index"], t["asset"])

    original = {key(t): t for t in old}
    retained = {key(t) for t in new}
    check(
        len(original) == len(old)
        and len(retained) == len(new)
        and retained <= original.keys(),
        "changed guard trades",
    )
    for t in new:
        for name in ("units", "entry", "exit", "net"):
            audit.near(t[name], original[key(t)][name])
    removed = [t["net"] for k, t in original.items() if k not in retained]
    return {
        "blocked": len(removed),
        "blocked_winners": sum(x > 0 for x in removed),
        "avoided_loss": -fsum(x for x in removed if x < 0),
        "missed_profit": fsum(x for x in removed if x > 0),
    }


def failures(main, boundary):
    # Keep every earlier admission gate. Additional paired checks cannot promote a failed run.
    def alias(r):
        return {
            **r,
            "books": {**r["books"], "conditional": r["books"][PRIMARY]},
            "conditional_paired": r["focus_paired"],
            "months": {
                k: {**tab, "conditional": tab[PRIMARY]}
                for k, tab in r["months"].items()
            },
        }

    failed = prior.failures(alias(main), alias(boundary))
    for kind, r in (("main", main), ("boundary", boundary)):
        if not r["books"][PRIMARY]["exclusions"]["robust"]:
            failed.append(kind + ":paired_stress")
        for level in LEVELS:
            for k in ("conditional", SHADOW):
                x = r["focus_paired"][level][k]
                if x["gain"] <= 0 or (x["excluding_strongest"] or 0) <= 0:
                    failed.append(kind + ":" + level + ":concentrated_vs_" + k)
    return sorted(set(failed))


def combined(p, ordinary, additional, reviews):
    a, b = prior.combined(p, ordinary, additional, reviews)
    augment(p, a, *ordinary, np.ones(len(ordinary[0][0]), bool))
    augment(p, b, *cash.panel.merge_for_history(ordinary, additional))
    a[0]["previous_failed"] = a[0]["failed"]
    a[0]["failed"] = failures(a[0], b[0])
    a[0]["screen_passed"] = not a[0]["failed"]
    return a, b


def evaluate(p, spec, files):
    baseline = fit.cash
    torch = fit.train.prepare()
    _, conditional_spec, _ = fit.parent()
    _, factor_spec, _ = fit.repaired.parent()
    _, reference, _ = fit.repaired.repaired.parent()
    _, exit_spec, _ = baseline.parent()
    _, adapt, _ = baseline.prior.parent()
    _, quality, _ = baseline.adapt.parent()
    _, relay = baseline.relay.validated()
    check(
        quality["data"]
        == adapt["data"]
        == relay["data"]
        == reference["data"]
        == factor_spec["data"]
        == conditional_spec["data"]
        == spec["data"]
        and exit_spec["data"]["norm"] == relay["data"]["norm"],
        "normalization drift",
    )
    state = cash.old.previous.prior.build(torch, relay)
    origin = baseline.quality.nets(torch, quality)
    scaled = baseline.adapt.nets(torch, adapt)
    exit_models = baseline.prior.nets(torch, exit_spec)
    choice = baseline.nets(torch, reference)
    factor = fit.repaired.repaired.nets(torch, factor_spec)
    conditional = fit.repaired.nets(torch, conditional_spec)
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
            | policy.fields(baseline.predict(torch, choice, x))
            | prior.control.forecast_fields(
                fit.repaired.repaired.predict(torch, factor, x)
            )
            | prior.forecast_fields(fit.repaired.predict(torch, conditional, x))
            | fields(fit.predict(torch, fresh, x))
        )

    for group, assets in p["groups"].items():
        local = dict(p, assets=assets, targets=[s for s in assets if s in p["targets"]])
        reviews = cash.old.Reviews(local, torch, exit_models, state[-1])
        view = archives.Panel(p, group, reviews, files)
        normal, aux = cash.panel.load(local, view, torch, state, extra)
        yield group, combined(local, normal, aux, reviews)
        del normal, aux, view, reviews
