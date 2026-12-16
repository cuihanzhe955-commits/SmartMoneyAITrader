"""Rank only the positions the frozen strategy was already allowed to open."""

import numpy as np


def choose(original, approved, rank):
    original, approved, rank = map(np.asarray, (original, approved, rank))
    if (
        original.ndim != 2
        or original.shape[1] != 8
        or approved.shape != original.shape
        or rank.shape != original.shape
        or original.dtype != bool
        or approved.dtype != bool
        or rank.dtype.kind != "f"
        or not np.isfinite(rank).all()
        or approved[:, [2, 4]].any()
        or (original & ~approved).any()
        or (original.sum(1) > 1).any()
    ):
        raise ValueError("invalid scheduled decision, risk mask or peer scores")
    result = np.zeros_like(original)
    rows = np.flatnonzero(original.any(1))
    order = np.where(approved[rows], rank[rows], -np.inf)
    best = order.argmax(1)
    source = original[rows].argmax(1)
    same_score = rank[rows, best] == rank[rows, source]
    result[rows, np.where(same_score, source, best)] = True
    return result
