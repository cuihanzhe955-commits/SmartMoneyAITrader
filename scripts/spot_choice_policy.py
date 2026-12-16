"""Cash-aware candidate choice. Feedback is delayed until all 721 minutes have closed."""

from __future__ import annotations

import numpy as np

from scripts import spot_exitguard_policy as previous
from scripts import spot_spread_policy as spread
from scripts.spot_model_store import require as check

ENTRY = ("solo", "choice_blend", "choice")
EXITS = ("choice_four", "choice_guard")
NAMES = (*previous.NAMES, *ENTRY, *EXITS)
FIELDS = ("pred", "breadth", "support", "relative", "tail")
KEY = "quality_choice_"
SAFETY = (*spread.anchor.SAFETY, "anchor_loss", "anchor_extreme", "anchor_excess")
EARLY = previous.EARLY
FINAL = previous.FINAL


def fields(forecast):
    return {KEY + k: forecast[k] for k in FIELDS}


def choose(t, known, pred, breadth, support, relative, tail):
    """Exactly the same safety set, reserve, tie, confirmation and schedule as Spread."""
    pred, breadth, support, relative, tail = map(
        np.asarray, (pred, breadth, support, relative, tail)
    )
    check(
        all(
            x.shape == (len(t), 8) and x.dtype.kind in "fiu" and np.isfinite(x).all()
            for x in (pred, breadth, support, relative, tail)
        ),
        "bad prediction grid",
    )
    check(all(np.all((x >= 0) & (x <= 1)) for x in (breadth, tail)), "bad probability")
    risk = {k: known[k] for k in SAFETY}
    _, net, margin, _, safe = spread.anchor.select(risk, pred.ravel(), t)
    allowed = (safe & (margin > 0)).reshape(-1, 8)
    strong = (breadth > 0.5) & (support > 0)
    flags = spread.schedule(t, allowed, relative - 300 * tail, strong)
    check(
        not (flags & ~allowed).any()
        and (net[flags.ravel()] > 0).all()
        and (np.diff(t[flags.any(1)]) >= 12 * spread.HOUR).all(),
        "unsafe selection",
    )
    return {
        "flags": flags,
        "safe": safe.reshape(-1, 8),
        "allowed": allowed,
        "strong": strong,
        "net": net.reshape(-1, 8),
        "margin": margin.reshape(-1, 8),
        "pred": pred,
    }


def selection(t, paths, v):
    # Existing causal bias debit. No trade label or next price enters choose().
    t = np.asarray(t)
    base, _, _, _ = spread.matured(t, paths, v)
    inputs = {k: v[k] for k in SAFETY}

    def scored(prefix):
        raw = v[prefix + "pred"].reshape(-1, 8)
        debit, _ = spread.anchor.history_check(t, raw, paths)
        return raw - debit[:, None]

    old = scored("spread_")
    new = scored(KEY)
    views = {}
    for arm, prefix, x in (
        ("spread", "spread_", 0.5 * (base["router"] + old)),
        ("solo", "spread_", old),
        ("choice_blend", KEY, 0.5 * (base["router"] + new)),
        ("choice", KEY, new),
    ):
        views[arm] = choose(
            t, inputs, x, *(v[prefix + k].reshape(-1, 8) for k in FIELDS[1:])
        )
    return views


def funnel(view, mask, y):
    sel = view["flags"][mask]
    eligible = view["safe"][mask]
    allowed = view["allowed"][mask]
    cost = eligible & (view["net"][mask] > 0)
    singleton = (allowed.sum(1) == 1) & ~(allowed & view["strong"][mask]).any(1)
    pred = view["pred"][mask]
    y = y.reshape(-1, 8)[mask]
    check(np.isfinite(y).all() and not (allowed & ~cost).any(), "margin inconsistency")
    return {
        "universe": len(sel) * 6,
        "safe": int(eligible.sum()),
        "after_cost": int(cost.sum()),
        "after_reserve": int(allowed.sum()),
        "allowed_times": int(allowed.any(1).sum()),
        "single_unsustained_times": int(singleton.sum()),
        "trades": int(sel.sum()),
        "gross_forecast_bp": float(pred[sel].mean()) if sel.any() else None,
        "gross_actual_bp": float(y[sel].mean()) if sel.any() else None,
        "mae_safe_bp": float(np.abs(pred[eligible] - y[eligible]).mean())
        if eligible.any()
        else None,
        "bias_safe_bp": float((pred[eligible] - y[eligible]).mean())
        if eligible.any()
        else None,
        "net_sign_safe": float(
            (
                (view["net"][mask][eligible] > 0)
                == (spread.tide.after_cost(y[eligible]) > 0)
            ).mean()
        )
        if eligible.any()
        else None,
    }
