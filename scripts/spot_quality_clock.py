"""Second, non-overlapping set of decision paths across UTC month boundaries."""

from __future__ import annotations

import numpy as np

from scripts.spot_model_store import require as check

MINUTE = 60_000
STEP = 240
HOLD = 720
PREFIX = 4560
SLOTS = 16


def bridge(before, after, prev_origin, next_origin):
    """Use exactly the past 76 hours to warm up the first signal. Never pad missing minutes."""
    x, y = map(np.asarray, (before, after))
    check(
        x.ndim in (2, 3)
        and x.shape[1:] == y.shape[1:]
        and x.shape[1] == 8
        and len(x) >= PREFIX
        and len(y) >= PREFIX
        and prev_origin + len(x) * MINUTE == next_origin
        and next_origin % 86400000 == 0,
        "nonadjacent panels",
    )
    return np.concatenate((x[-PREFIX:], y[:PREFIX])), next_origin - PREFIX * MINUTE


def boundaries(origin, previous_end, first_primary):
    """Require that every realization ends before the first ordinary monthly decision."""
    idx = PREFIX + np.arange(SLOTS, dtype=np.int64) * STEP
    t = origin + idx * MINUTE
    check(
        t[0] % 86400000 == 0
        and t[0] > previous_end + HOLD * MINUTE
        and t[-1] + (HOLD + 1) * MINUTE <= first_primary
        and first_primary == t[0] + PREFIX * MINUTE,
        "overlapping holdout clocks",
    )
    return idx


def disconnected(primary, extra):
    """Validation is at the price-path level, not a claim of IID dates or an unseen regime."""
    a, b = map(np.asarray, (primary, extra))
    check(
        a.ndim == b.ndim == 1
        and a.dtype.kind == b.dtype.kind == "i"
        and a.size
        and b.size
        and np.all(np.diff(a) >= STEP * MINUTE)
        and np.all(np.diff(b) >= STEP * MINUTE),
        "unordered decisions",
    )
    ix = np.searchsorted(a, b)
    check((ix > 0).all() and (ix < len(a)).all(), "extrapolated clock")
    check(
        np.all(b - a[ix - 1] > HOLD * MINUTE) and np.all(a[ix] - b > HOLD * MINUTE),
        "duplicate evaluation path",
    )
