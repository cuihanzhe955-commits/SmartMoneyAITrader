"""One shadow rule: shrink only the still-positive bias of previously selected forecasts."""

from __future__ import annotations

from math import fsum

import numpy as np

from scripts import spot_choice_policy as policy
from scripts import spot_model_store as store
from scripts import spot_stress_readout as audit
from scripts.spot_pickbias_calibration import metrics

check = store.require
WINDOW = 28 * 86_400_000
DELAY = 721 * 60_000
HOUR = 3_600_000
PRIOR = 14
MAX_ERROR = 300.0
MAX_DEBIT = 100.0


def debit(t, signal, pred, y):
    """Residual error after the existing broad debit; never learn from an unclosed signal."""
    check(
        t.ndim == 1
        and t.dtype.kind == "i"
        and len(t)
        and (np.diff(t) >= 4 * HOUR).all()
        and (t % (4 * HOUR) == 0).all(),
        "invalid decision clock",
    )
    check(
        pred.shape == y.shape == signal.shape == (len(t), 8)
        and signal.dtype == bool
        and not signal[:, [2, 4]].any()
        and (signal.sum(axis=1) <= 1).all()
        and (np.diff(t[signal.any(1)]) >= 12 * HOUR).all(),
        "invalid picks",
    )
    row, col = np.nonzero(signal)
    picked = t[row]
    out = np.zeros(len(t), dtype=np.float64)
    observed = np.zeros(len(t), dtype=np.int64)
    # The old arm is frozen, so even a rejected shadow order can be scored after 721 minutes.
    for i, now in enumerate(t):
        lo = int(np.searchsorted(picked, now - WINDOW))
        hi = int(np.searchsorted(picked, now - DELAY, side="right"))
        if hi <= lo:
            continue
        ix = (row[lo:hi], col[lo:hi])
        error = pred[ix] - y[ix]
        check(np.isfinite(error).all(), "missing matured observation")
        observed[i] = hi - lo
        out[i] = max(
            0.0,
            min(
                MAX_DEBIT,
                fsum(np.clip(error, -MAX_ERROR, MAX_ERROR)) / (hi - lo + PRIOR),
            ),
        )
    return out, observed


def filter_view(t, v, base):
    """Only reject an existing ticket. No replacement, ranking change, or higher exposure."""
    y = v["swing_truth"].reshape(-1, 8)
    base_flags, pred = base["flags"], base["pred"]
    delta, counts = debit(t, base_flags, pred, y)
    adjusted = pred - delta[:, None]
    guards = {k: v[k] for k in policy.SAFETY}
    _, net, margin, _, safe = policy.spread.anchor.select(guards, adjusted.ravel(), t)
    margin, net, safe = [x.reshape(-1, 8) for x in (margin, net, safe)]
    check(
        np.array_equal(safe, base["safe"]) and (margin <= base["margin"] + 1e-8).all(),
        "risk drift",
    )
    flags = base_flags & safe & (margin > 0) & (net > 0)
    check(
        not (flags & ~base_flags).any() and not (flags & ~base["allowed"]).any(),
        "new risk exposure",
    )
    return {
        "flags": flags,
        "pred": adjusted,
        "margin": margin,
        "safe": safe,
        "debits": delta,
        "counts": counts,
    }


def paired(y, views, mask, baseline="factor", candidate="conditional"):
    reference, new = views[baseline], views[candidate]
    common = np.logical_and.reduce([v["safe"] for v in views.values()])
    check(not common[:, [2, 4]].any(), "benchmark assets traded")
    all_masks = {
        "common_safe": common,
        "old_entries": reference["flags"],
        "new_entries": new["flags"],
    }
    out = {}
    for population, ix in all_masks.items():
        out[population] = {
            k: metrics(a["pred"][mask], y[mask], ix[mask]) for k, a in views.items()
        }
    out["own_entries"] = {
        k: metrics(a["pred"][mask], y[mask], a["flags"][mask]) for k, a in views.items()
    }
    return out


def settlement(books, rows, lookup, view, t, mask):
    """Revalue only preserved quantities at the same historical minutes and both cost levels."""
    ids = {
        (int(t[i]), int(k)): (i, k)
        for i, k in np.argwhere(view["flags"] & mask[:, None])
    }
    subset = {}
    for level in audit.LEVELS:
        chosen = []
        for original in rows[level]:
            order = (original["time"], original["index"])
            if order not in ids:
                continue
            i, k = ids[order]
            chosen.append(
                dict(
                    original,
                    arm="residual_guard",
                    predicted_bp=float(view["pred"][i, k]),
                    risk_margin_bp=float(view["margin"][i, k]),
                )
            )
        check([(q["time"], q["index"]) for q in chosen] == list(ids), "ticket mismatch")
        subset[level] = chosen
    ledger = {
        k: audit.ledger(subset[k], cost, lookup) for k, cost in audit.LEVELS.items()
    }
    weeks = audit.paired_weeks(ledger["base"]["weekly"], ledger["stress"]["weekly"])
    for k, key in (("base", "regular_week"), ("stress", "stress_week")):
        ledger[k]["best_week"] = weeks[key]
        ledger[k]["without_best_week"] = weeks[k + "_ex"]
    result = audit.verify_pair(ledger, subset, lookup)
    result["excluded"] = {}
    for k in audit.LEVELS:
        omitted = [r["net"] for r in rows[k] if (r["time"], r["index"]) not in ids]
        audit.near(books[k]["net"], result[k]["net"] + fsum(omitted))
        result["excluded"][k] = {
            "avoided_loss": -fsum(x for x in omitted if x < 0),
            "missed_profit": fsum(x for x in omitted if x > 0),
            "blocked": len(omitted),
            "blocked_winners": sum(x > 0 for x in omitted),
        }
    return result, subset
