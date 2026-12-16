"""Closed-forecast adaptation, with no price labels or realized outcomes in any veto."""

from __future__ import annotations

import numpy as np

from scripts import spot_quality_policy as fixed
from scripts import spot_tide_model as cost
from scripts.spot_model_store import require as check

HOUR = 3_600_000
WINDOW = 28 * 24 * HOUR
MIN_HISTORY = 42
UNIT = 250.0
LIMIT = 5.0
EXTRA = ("rolling", "relative", "adapt")
NAMES = (*fixed.NAMES, *EXTRA)


def objective(gross, scale):
    """Preserve the sign of a round-trip net return at a known, ex-ante volatility scale."""
    y, s = map(np.asarray, (gross, scale))
    check(
        y.ndim == 1
        and y.shape == s.shape
        and len(y) > 0
        and len(y) % 8 == 0
        and all(z.dtype.kind in "iuf" and np.isfinite(z).all() for z in (y, s))
        and (y > -10000).all()
        and (s > 0).all(),
        "invalid normalized target",
    )
    # Invert the existing encoder once: labels() applies after_cost internally.
    score = UNIT * np.clip(cost.after_cost(y.astype(np.float64)) / s, -LIMIT, LIMIT)
    return cost.before_cost(score)


def fields(previous, current, cuts):
    """Store raw members to make every vote independently reconstructible."""
    check(previous.shape == current.shape, "member clock mismatch")
    base = fixed.decision_fields(previous, cuts)
    fixed.market(current)
    for key, data in (("previous", previous), ("normalized", current)):
        for i, item in enumerate(data):
            base[f"quality_{key}_{i}"] = item.ravel()
    return base


def rolling(t, scores, *, relative):
    """Each threshold uses earlier forecast rows only, never the current observation."""
    t = np.asarray(t)
    check(
        t.ndim == 1
        and t.dtype.kind == "i"
        and len(t) > 0
        and np.all(t >= 0)
        and np.all(t < 253402300800000)
        and np.all(t % (4 * HOUR) == 0)
        and np.all(np.diff(t) >= 4 * HOUR),
        "invalid evaluation clock",
    )
    scores = np.asarray(scores)
    med = fixed.market(scores)[:, :, None]
    check(scores.shape[1] == len(t), "unaligned forecasts")
    measure = scores - med if relative else med
    votes = np.zeros((len(t), 8), dtype=np.int64)
    counts = np.zeros(len(t), dtype=np.int64)
    for i, start in enumerate(np.searchsorted(t, t - WINDOW, side="left")):
        counts[i] = i - start
        if counts[i] < MIN_HISTORY:
            continue
        cut = np.quantile(measure[:, start:i], 0.25, axis=1)
        # Relative weakness must actually be below the contemporaneous group median.
        weak = measure[:, i] < np.minimum(cut, 0.0)
        votes[i] = (weak & (scores[:, i] < 0)).sum(axis=0)
    votes[:, [2, 4]] = 0
    return votes, counts


def signals(t, v):
    def members(name):
        return np.stack(
            [np.asarray(v[f"quality_{name}_{i}"]).reshape(-1, 8) for i in range(3)]
        )

    prior, new = members("previous"), members("normalized")
    out = {}
    for name, member, relative in (
        ("rolling", prior, False),
        ("relative", prior, True),
        ("adapt", new, True),
    ):
        votes, n = rolling(t, member, relative=relative)
        out[name] = votes
        for ix in sorted({0, min(len(t) - 1, MIN_HISTORY), len(t) // 2, len(t) - 1}):
            # Direct row reference, with independent slicing to check for look-ahead.
            history = (t < t[ix]) & (t >= t[ix] - WINDOW)
            check(int(history.sum()) == n[ix], "history count")
            if n[ix] < MIN_HISTORY:
                check(not votes[ix].any(), "cold-start veto")
                continue
            prior_scores = member[:, history]
            center = fixed.market(prior_scores)[:, :, None]
            here = fixed.market(member[:, ix : ix + 1])
            raw = prior_scores - center if relative else center
            test = member[:, ix] - here if relative else here
            level = np.minimum(np.percentile(raw, 25, axis=1), 0.0)
            result = ((test < level) & (member[:, ix] < 0)).sum(0)
            result[[2, 4]] = 0
            check(np.array_equal(result, votes[ix]), "past-only gate disagreement")
    return out, n
