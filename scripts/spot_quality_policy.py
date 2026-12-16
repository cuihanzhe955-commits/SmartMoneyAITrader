"""Weak-market veto on a fixed set of already risk-qualified 12 hour positions."""

from __future__ import annotations

import numpy as np

from scripts import spot_relay_policy as parent
from scripts import spot_spread_model as net
from scripts import spot_tide_model as cost
from scripts.spot_model_store import require as check

TARGETS = net.TARGETS
PAIRS = {"quality_peer": "peer", "quality": "relay"}
NAMES = (*parent.NAMES, *PAIRS)


def objective(gross):
    """Training target, not P/L. Temper single-token noise with the central four moves."""
    y = np.asarray(gross)
    check(
        y.ndim == 1
        and len(y) > 0
        and len(y) % 8 == 0
        and y.dtype.kind in "iuf"
        and np.isfinite(y).all()
        and (y > -10000).all(),
        "bad return labels",
    )
    y = y.astype(np.float64).reshape(-1, 8)
    basket = np.sort(y[:, TARGETS], axis=1)[:, 1:-1].mean(1)
    return (0.5 * y + 0.5 * basket[:, None]).ravel()


def outputs(torch, nets, x):
    from scripts.spot_spread_train import patch

    check(len(nets) == 3, "required three training members")
    return np.stack(
        [
            cost.after_cost(net.decode([patch.predict(torch, member, x)])["pred"])
            for member in nets
        ]
    ).reshape(3, -1, 8)


def market(values):
    x = np.asarray(values)
    check(
        x.ndim == 3
        and x.shape[0] == 3
        and x.shape[1] > 0
        and x.shape[2] == 8
        and x.dtype.kind in "iuf"
        and np.isfinite(x).all(),
        "bad ensemble scores",
    )
    return np.median(x[:, :, TARGETS], axis=2)


def calibrate(forecasts):
    # No test label, ticket count or test P/L defines this cutoff.
    scores = market(forecasts)
    check(scores.shape[1] >= 100, "small calibration panel")
    return np.minimum(0.0, np.quantile(scores, 0.25, axis=1)).tolist()


def decision_fields(values, cutoffs):
    scores = market(values)
    limits = np.asarray(cutoffs)
    check(
        limits.shape == (3,)
        and limits.dtype.kind in "iuf"
        and np.isfinite(limits).all()
        and (limits <= 0).all(),
        "unsealed cutoffs",
    )
    weak = scores < limits[:, None]
    no_edge = np.asarray(values) < 0
    votes = np.sum(weak[:, :, None] & no_edge, axis=0)
    return {
        "quality_votes": votes.ravel(),
        "quality_market": np.median(scores, axis=0).repeat(8),
        "quality_edge": np.median(values, axis=0).ravel(),
    }


def apply(flags, votes):
    f, v = np.asarray(flags), np.asarray(votes)
    check(
        f.ndim == 2
        and f.shape[1] == 8
        and f.dtype == bool
        and (f.sum(1) <= 1).all()
        and not f[:, [2, 4]].any()
        and v.shape == (f.size,)
        and v.dtype.kind in "iu"
        and ((v >= 0) & (v <= 3)).all(),
        "bad veto inputs",
    )
    # No replacement, extra entry or 12h cooldown reset on a rejection.
    return f & (v.reshape(f.shape) < 2)
