"""Cost-aware forecast decisions with the peer model's risk, ranking and ledger intact."""

from collections import defaultdict
from math import fsum

import numpy as np

from scripts import spot_anchor_policy as anchor
from scripts import spot_peer_policy as peer
from scripts import spot_tide_funnel as funnel
from scripts import spot_tide_model as model
from scripts.spot_model_store import require as check

LEVELS = ("base", "stress")


def forecast_view(v):
    """Replace the forecast only. A model never replaces or lowers any risk threshold."""
    pred = v["tide_pred"]
    common = v["tide_market"]
    check(
        pred.shape == common.shape == v["eligible"].shape
        and np.isfinite(pred).all()
        and np.isfinite(common).all()
        and np.allclose(common.reshape(-1, 8), common[::8, None], atol=1e-6, rtol=0),
        "incorrect forecast grid",
    )
    return {
        **v,
        "anchor_pred": pred,
        "anchor_common": common,
        "anchor_alpha": pred - common,
    }


def market_metrics(v, old_debit, new_debit, prior_up):
    def center(a):
        return a.reshape(-1, 8)[:, model.TARGETS].mean(1)

    truth = center(v["swing_truth"])
    previous = center(v["anchor_pred"]) - old_debit
    new = center(v["tide_pred"]) - new_debit
    check(
        truth.shape == previous.shape == new.shape and 0 <= prior_up <= 1,
        "wrong market timing",
    )

    def rate(p):
        return float(np.mean((p > 0) == (truth > 0)))

    return {
        "timestamps": len(truth),
        "prior": float(((truth > 0) == (prior_up > 0.5)).mean()),
        "peer": rate(previous),
        "tide": rate(new),
        "sign_head": rate(v["tide_market_up"][::8] - 0.5),
        "up_share": float((truth > 0).mean()),
        "prior_probability": prior_up,
        "tide_mae": float(np.abs(new - truth).mean()),
        "peer_mae": float(np.abs(previous - truth).mean()),
    }


def measure(stamps, paths, v, discount, assets, prior):
    view = forecast_view(v)
    direct, dlog = anchor.measure(stamps, paths, view, discount, assets, prior)
    result, tickets = peer.measure(stamps, paths, view, discount, assets, direct)
    trace = funnel.summarize(view, stamps, discount)
    check(
        trace["steps"]["traded"]["rows"] == result["metrics"]["traded"]
        and trace["multi"] == result["metrics"]["multi"],
        "signal count mismatch",
    )
    for row in tickets:
        j = int(np.searchsorted(stamps, row["time"]))
        k = j * 8 + row["index"]
        row.update(
            raw_bp=float(v["tide_pred"][k]),
            feedback_bp=float(discount[j]),
            market_up=float(v["tide_market_up"][k]),
            net_win=float(v["tide_win"][k]),
            stress_win=float(v["tide_stress_win"][k]),
            net_bp=float(model.after_cost(row["pred_bp"])),
        )
        check(
            row["net_bp"] > 0
            and row["margin_bp"] > 0
            and row["asset"] in row["allowed"],
            "unfunded or vetoed ticket",
        )
    return direct, result, dlog, tickets, trace


def attribution(old, new, level):
    """Split ledger differences by actual decision time. Overlapping counterfactuals are not added."""

    def by_time(rows):
        seq = [x for x in rows if x["level"] == level]
        out = {r["time"]: r for r in seq}
        check(len(out) == len(seq), "duplicate ticket time")
        return out

    a, b = by_time(old), by_time(new)
    added = sorted(b.keys() - a.keys())
    removed = sorted(a.keys() - b.keys())
    both = sorted(a.keys() & b.keys())
    changed = []
    weeks = defaultdict(list)
    for t in sorted(a.keys() | b.keys()):
        before = a[t]["net"] if t in a else 0.0
        after = b[t]["net"] if t in b else 0.0
        if t in a and t in b:
            check(a[t]["week"] == b[t]["week"], "unaligned ISO week")
            if a[t]["asset"] == b[t]["asset"]:
                check(
                    abs(before - after) < 1e-9, "identical order, inconsistent amount"
                )
            else:
                changed.append(after - before)
        week = (b[t] if t in b else a[t])["week"]
        weeks[week].append(after - before)
    deltas = {w: fsum(vals) for w, vals in weeks.items()}
    gain = fsum(deltas.values())
    top = max(sorted(deltas), key=deltas.get, default=None)
    added_net = fsum(b[t]["net"] for t in added)
    removed_net = fsum(a[t]["net"] for t in removed)
    switching = fsum(changed)
    check(
        abs(gain - (added_net - removed_net + switching)) < 1e-8,
        "timing difference does not reconcile",
    )
    return {
        "added": len(added),
        "removed": len(removed),
        "unchanged_clock": len(both),
        "reranked": len(changed),
        "added_net": added_net,
        "removed_net": removed_net,
        "reranked_gain": switching,
        "gain": gain,
        "strongest_week": top,
        "gain_ex_top": (gain - deltas[top]) if len(deltas) > 1 else None,
        "weekly": deltas,
    }


def verdict(r):
    arms = r["challengers"]
    current = arms["tide"]
    baseline = arms["peer"]
    monthly = {u: {"adaptive": m["tide"]} for u, m in r["monthly"].items()}
    result = anchor.verdict(
        r["baseline"], monthly, {"adaptive": current, "static": arms["static"]}
    )
    fails = result["failures"]
    directions = r["market"]
    if directions["tide"] <= max(directions["peer"], directions["prior"]):
        fails.append("market_direction")
    if current["metrics"]["traded"] <= baseline["metrics"]["traded"]:
        fails.append("no_more_executions")
    if current["metrics"]["multi"] < 30:
        fails.append("multi_option_sample")
    for level in LEVELS:
        a = baseline["books"][level]["book"]
        b = current["books"][level]["book"]
        changes = r["attribution"][level]
        check(abs(b["net"] - a["net"] - changes["gain"]) < 1e-7, "total delta mismatch")
        if len(b["weekly"]) < 12:
            fails.append(level + ":active_weeks")
        if b["net"] <= max(
            arms[n]["books"][level]["book"]["net"]
            for n in ("adaptive", "peer", "direction")
        ):
            fails.append(level + ":new_controls")
        if changes["added_net"] <= 0 or (changes["gain_ex_top"] or 0) <= 0:
            fails.append(level + ":timing_concentration")
        if b["mean"] is None or a["mean"] is None or b["mean"] <= a["mean"]:
            fails.append(level + ":peer_per_ticket")
    result.update(failures=sorted(fails), passed=not fails)
    return result
