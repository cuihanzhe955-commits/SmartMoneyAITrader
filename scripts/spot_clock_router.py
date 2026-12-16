"""A paired, predeclared offline router. Only matured forecasts enter its past score."""

from __future__ import annotations

from math import fsum

import numpy as np

from scripts import spot_anchor_policy as anchor
from scripts import spot_peer_policy as peer
from scripts import spot_swing_economics as economics
from scripts import spot_swing_ledger as ledger
from scripts import spot_tide_model as model
from scripts import spot_tide_policy as tide
from scripts.spot_model_store import require as check

HOUR = 3600000
LAG = 721 * 60000
WINDOW = 28 * 24 * HOUR
MINIMUM = 14
ASSETS = ledger.TARGETS


def route(t, peer, tide, truth):
    """Choose the new forecaster only on two strict wins. No voting on the latest P&L."""
    t = np.asarray(t)
    check(
        t.ndim == 1
        and len(t)
        and t.dtype.kind == "i"
        and np.all(t >= 0)
        and np.all(t <= ledger.LAST_DECISION_MS)
        and np.all(t % (4 * HOUR) == 0)
        and np.all(np.diff(t) >= 4 * HOUR),
        "unaligned decision clock",
    )
    forecasts = [np.asarray(x, dtype=np.float64) for x in (peer, tide, truth)]
    check(
        all(x.shape == (len(t), 6) and np.isfinite(x).all() for x in forecasts),
        "expected six complete assets per decision",
    )
    choices = np.zeros(len(t), dtype=bool)
    counts = np.zeros(len(t), dtype=np.int64)
    votes = np.zeros(len(t), dtype=np.int64)
    anchors = np.flatnonzero(np.isin(t // HOUR % 24, [4, 16]))
    times = t[anchors]
    for j, now in enumerate(t):
        start = times.searchsorted(now - WINDOW)
        end = times.searchsorted(now - LAG, side="right")
        history = anchors[start:end]
        counts[j] = len(history)
        if len(history) < MINIMUM:
            continue
        a, b, actual = (x[history] for x in forecasts)
        open_net = model.after_cost(actual) > 0
        market_up = actual.mean(1) > 0

        def scores(x, market_up=market_up, open_net=open_net, actual=actual):
            return np.array(
                [
                    np.count_nonzero((x.mean(1) > 0) == market_up),
                    np.count_nonzero((model.after_cost(x) > 0) == open_net),
                    -np.abs(x - actual).mean(),
                ]
            )

        votes[j] = int((scores(b) > scores(a)).sum())
        choices[j] = votes[j] >= 2
    return choices, counts, votes


def aligned(book, reference):
    """Remove the candidate's best ISO week from both accounts, without replacing entries."""
    w = book["best_week"]
    if w is None or len(book["weekly"]) < 2:
        return None
    original = fsum(v for k, v in reference["weekly"].items() if k != w)
    net = fsum(v for k, v in book["weekly"].items() if k != w)
    check(
        abs(net - book["without_best_week"]) < 1e-7, "best week removed inconsistently"
    )
    return {"week": w, "candidate": net, "peer": original, "gain": net - original}


def accounting(stamps, paths, flags, level):
    slip = economics.LEVELS[level]
    b, tickets = ledger.settle(stamps, paths, flags, slip)
    economics.audit_cash(stamps, paths, flags, slip, b, tickets)
    return b, tickets


def veto_analysis(view, stamps, debit):
    """Row diagnostics only. Rejected rows may overlap and never add to account P&L."""
    pred = view["anchor_pred"] - debit.repeat(8)
    _, net, margin, _, safe = anchor.select(view, pred, stamps)
    eligible = view["eligible"]
    groups = {
        "direction": eligible & (pred <= 0),
        "cost": eligible & (pred > 0) & (net <= 0),
        "reserve": eligible & (net > 0) & (margin <= 0),
        "risk": eligible & (margin > 0) & ~safe,
        "admitted": safe & (margin > 0),
    }
    check(
        np.array_equal(sum(groups.values()), eligible.astype(int)),
        "non-exclusive veto reasons",
    )
    realized = model.after_cost(view["swing_truth"])
    return {
        k: {
            "n": int(mask.sum()),
            "positive": int((realized[mask] > 0).sum()),
            "mean_net_bp": float(realized[mask].mean()) if mask.any() else None,
        }
        for k, mask in groups.items()
    }


def compare(stamps, paths, v, originals):
    # Debit estimates are recomputed from price paths by a function that also
    # checks the same 721-minute delay and validates prefixes independently.
    old = v
    new = tide.forecast_view(v)
    views = [old, new]
    debit = [
        anchor.history_check(stamps, row["anchor_pred"].reshape(-1, 8), paths)[0]
        for row in views
    ]
    previous, candidate = [
        row["anchor_pred"].reshape(-1, 8)[:, ASSETS] - d[:, None]
        for row, d in zip(views, debit, strict=True)
    ]
    observed = v["swing_truth"].reshape(-1, 8)[:, ASSETS]
    choice, count, votes = route(stamps, previous, candidate, observed)
    for i in sorted({0, len(stamps) // 2, len(stamps) - 1}):
        labels = observed[: i + 1].copy()
        labels[stamps[: i + 1] + LAG > stamps[i]] = 1e4
        earlier = route(stamps[: i + 1], previous[: i + 1], candidate[: i + 1], labels)
        check(
            all(
                np.array_equal(a, b[: i + 1])
                for a, b in zip(earlier, (choice, count, votes), strict=True)
            ),
            "future-dependent routing",
        )
    switched = dict(old)
    for key in ("anchor_pred", "anchor_common", "anchor_alpha"):
        switched[key] = np.where(np.repeat(choice, 8), new[key], old[key])
    views.append(switched)
    debit.append(np.where(choice, debit[1], debit[0]))
    result = {
        "selection_count": int(choice.sum()),
        "timestamps": len(stamps),
        "history_ok": int((count >= MINIMUM).sum()),
        "books": {},
        "veto": {},
    }
    log = []
    flags_per_arm = {}
    for name, view, d in zip(("peer", "tide", "router"), views, debit, strict=True):
        # Apply a single combined position clock AFTER choosing the forecaster.
        _, _, _, flags, allowed = peer.permitted(view, stamps, d)
        check(not (flags & ~allowed).any(), "risk veto lost")
        flags_per_arm[name] = flags
        result["books"][name] = {}
        result["veto"][name] = veto_analysis(view, stamps, d)
        for level in economics.LEVELS:
            b, rows = accounting(stamps, paths, flags, level)
            if name != "router":
                expected = originals[name]["books"][level]["book"]
                check(b == expected, "control does not match settled primary ledger")
            else:
                log.extend({**x, "level": level} for x in rows)
            result["books"][name][level] = b
    result["matched"] = {
        key: {
            level: aligned(result["books"][key][level], result["books"]["peer"][level])
            for level in economics.LEVELS
        }
        for key in ("tide", "router")
    }
    trace = [
        {
            "time": int(stamp),
            "count": int(count[i]),
            "votes": int(votes[i]),
            "selected": "tide" if choice[i] else "peer",
            "trade": [int(k) for k in np.flatnonzero(flags_per_arm["router"][i])],
        }
        for i, stamp in enumerate(stamps)
    ]
    return result, trace, log
