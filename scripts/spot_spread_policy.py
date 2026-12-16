"""Closed-minute 12h selection. All methods share the original risk vetoes."""

import numpy as np

from scripts import spot_anchor_policy as anchor
from scripts import spot_clock_router as clock
from scripts import spot_peer_policy as peer
from scripts import spot_spread_model as model
from scripts import spot_swing_ledger as ledger
from scripts import spot_tide_model as tide
from scripts.spot_model_store import require as check

HOUR = 3600000
NAMES = ("peer", "tide", "router", "support", "spread_raw", "spread")


def schedule(stamps, allowed, ranking, confirmed):
    t, allowed, ranking, confirmed = map(
        np.asarray, (stamps, allowed, ranking, confirmed)
    )
    check(
        t.ndim == 1
        and t.dtype.kind == "i"
        and np.all(t >= 0)
        and np.all(t <= ledger.LAST_DECISION_MS)
        and np.all(t % (4 * HOUR) == 0)
        and np.all(np.diff(t) >= 4 * HOUR),
        "invalid trading clock",
    )
    check(
        allowed.shape == ranking.shape == confirmed.shape == (len(t), 8)
        and allowed.dtype == confirmed.dtype == bool
        and ranking.dtype.kind in "fiu"
        and np.isfinite(ranking).all()
        and not allowed[:, [2, 4]].any(),
        "invalid eligibility or rank",
    )
    flags = np.zeros_like(allowed)
    free = 0
    for j in np.flatnonzero(allowed.any(1)):
        if t[j] < free:
            continue
        options = np.flatnonzero(allowed[j])
        if len(options) == 1 and not confirmed[j, options[0]]:
            continue
        k = options[np.argmax(ranking[j, options])]
        flags[j, k] = True
        free = int(t[j]) + 12 * HOUR
    return flags


def matured(stamps, paths, v):
    # Independent window check includes both the 721 minute realization delay
    # and an explicit price-prefix perturbation for all three correction streams.
    t = stamps
    bank = {}
    for name in ("anchor_pred", "tide_pred", "spread_pred"):
        raw = v[name].reshape(-1, 8)
        correction, _ = anchor.history_check(t, raw, paths)
        bank[name] = raw - correction[:, None]
    y = v["swing_truth"].reshape(-1, 8)[:, model.TARGETS]
    a, b = bank["anchor_pred"], bank["tide_pred"]
    choices, n, votes = clock.route(t, a[:, model.TARGETS], b[:, model.TARGETS], y)
    routed = np.where(choices[:, None], b, a)
    # Equal-weight blend is fixed, including at dates where the parent stayed
    # in cash. The cost test and every independent veto are then applied again.
    forecasts = {
        "peer": a,
        "tide": b,
        "router": routed,
        "spread": 0.5 * (routed + bank["spread_pred"]),
    }
    return forecasts, choices, n, votes


def positions(t, forecasts, v):
    # Do not expose any label, path or forward return to the order filters.
    fields = (
        *anchor.SAFETY,
        "anchor_loss",
        "anchor_extreme",
        "anchor_excess",
        "peer_rank",
    )
    known = {k: v[k] for k in fields}

    def grid(k):
        z = v["spread_" + k].reshape(-1, 8)
        check(z.shape == (len(t), 8) and np.isfinite(z).all(), "nonfinite score")
        return z

    breadth = grid("breadth")
    tail = grid("tail")
    check(
        ((breadth >= 0) & (breadth <= 1) & (tail >= 0) & (tail <= 1)).all(),
        "invalid probabilities",
    )
    confirm = (breadth > 0.5) & (grid("support") > 0)
    rank = grid("relative") - 300 * tail
    selected = {}

    def keep(name, flags, allowed, pred, margin):
        ix = flags.ravel()
        check(
            not np.any(flags & ~allowed)
            and np.all(tide.after_cost(pred.ravel()[ix]) > 0)
            and np.all(margin[ix] > 0)
            and (np.diff(t[flags.any(1)]) >= 12 * HOUR).all(),
            "unsafe signal",
        )
        selected[name] = (flags, allowed, pred, margin.reshape(-1, 8))

    for key in ("peer", "tide", "router", "spread"):
        pred = forecasts[key]
        check(pred.shape == (len(t), 8) and np.isfinite(pred).all(), "forecast grid")
        signal = {**known, "anchor_pred": pred.ravel()}
        _, margin, _, original, allowed = peer.permitted(signal, t, np.zeros(len(t)))
        if key != "spread":
            keep(key, original, allowed, pred, margin)
        if key == "router":
            # Same ranker. Preserve the original tie rule by taking its margin leader first.
            rank_old = v["peer_rank"].reshape(-1, 8).astype(float, copy=True)
            leader = np.where(allowed, margin.reshape(-1, 8), -np.inf).argmax(1)
            tie = (
                rank_old[np.arange(len(t)), leader]
                == np.where(allowed, rank_old, -np.inf).max(1)
            ) & allowed.any(1)
            rank_old[tie, leader[tie]] = np.nextafter(
                rank_old[tie, leader[tie]], np.inf
            )
            check(
                np.array_equal(
                    schedule(t, allowed, rank_old, np.ones_like(allowed)), original
                ),
                "parent clock or ties changed",
            )
            keep(
                "support",
                schedule(t, allowed, rank_old, confirm),
                allowed,
                pred,
                margin,
            )
        if key == "spread":
            keep(
                "spread_raw",
                schedule(t, allowed, rank, np.ones_like(allowed)),
                allowed,
                pred,
                margin,
            )
            keep("spread", schedule(t, allowed, rank, confirm), allowed, pred, margin)
    return selected


def metrics(t, paths, v, assets, start=0):
    forecasts, choice, counts, votes = matured(t, paths, v)
    selected = positions(t, forecasts, v)
    check(0 <= start < len(t), "no scored period")
    # A separate recent panel has no carry-in from November.
    if start:
        check(t[start] - t[start - 1] >= 12 * HOUR, "overlapping supplemental sample")
    ts = t[start:]
    sequence = paths[start:]
    truth = v["swing_truth"].reshape(-1, 8)[start:][:, model.TARGETS]
    books = {}
    log = []
    trace = []
    for arm, (flag, allowed, pred, margin) in selected.items():
        flag, allowed, pred, margin = (a[start:] for a in (flag, allowed, pred, margin))
        selected_scores = pred[:, model.TARGETS]
        solo = allowed.sum(1) == 1
        b = {
            "approved": int(allowed.sum()),
            "opportunities": int(allowed.any(1).sum()),
            "solo": int((solo & flag.any(1)).sum()),
            "multi": int((~solo & flag.any(1)).sum()),
            "direction": float(
                ((selected_scores.mean(1) > 0) == (truth.mean(1) > 0)).mean()
            ),
            "mae_bp": float(np.abs(selected_scores - truth).mean()),
            "cost_accuracy": float(
                (
                    (tide.after_cost(selected_scores) > 0)
                    == (tide.after_cost(truth) > 0)
                ).mean()
            ),
            "books": {},
        }
        for level in ("base", "stress"):
            book, rows = clock.accounting(ts, sequence, flag, level)
            b["books"][level] = book
            for row, (i, k) in zip(rows, np.argwhere(flag), strict=True):
                z = (start + i) * 8 + k
                log.append(
                    {
                        **row,
                        "asset": assets[k],
                        "level": level,
                        "arm": arm,
                        "pred_bp": float(pred[i, k]),
                        "margin_bp": float(margin[i, k]),
                        "options": int(allowed[i].sum()),
                        "other_breadth": float(v["spread_breadth"][z]),
                        "other_bp": float(v["spread_support"][z]),
                    }
                )
        books[arm] = b
    for i in range(start, len(t)):
        trace.append(
            {
                "time": int(t[i]),
                "new": bool(choice[i]),
                "history": int(counts[i]),
                "votes": int(votes[i]),
                "flags": {
                    k: [int(m) for m in np.flatnonzero(vv[0][i])]
                    for k, vv in selected.items()
                },
            }
        )
    return books, log, trace
