"""Causal feedback from completed spot-anchor windows on a fixed UTC grid."""

from collections import deque

import numpy as np

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_LOOKBACK_MS = 28 * _DAY_MS
_COMPLETION_MS = 721 * 60_000
_CONTEXT_HOURS = (4, 16)
_TARGETS = (0, 1, 3, 5, 6, 7)


def correction(
    stamps: np.ndarray,
    forecast_bp: np.ndarray,
    entry: np.ndarray,
    exit_price: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the penalty in basis points and the completed-window count.

    The two daily contexts have adjacent half-open execution windows from
    decision +1 minute through decision +721 minutes. Their outcomes enter
    the estimate only at or after the latter timestamp.
    """
    if (
        not isinstance(stamps, np.ndarray)
        or stamps.ndim != 1
        or stamps.dtype != np.int64
    ):
        raise ValueError("stamps must be a one-dimensional int64 array")
    if np.any(stamps[1:] <= stamps[:-1]) or np.any(stamps % (4 * _HOUR_MS)):
        raise ValueError("stamps must be strictly increasing on the four-hour UTC grid")

    inputs = (
        ("forecast_bp", forecast_bp),
        ("entry", entry),
        ("exit_price", exit_price),
    )
    for name, values in inputs:
        if (
            not isinstance(values, np.ndarray)
            or values.shape != (len(stamps), 8)
            or values.dtype.kind not in "iuf"
        ):
            raise ValueError(f"{name} must be a real array with shape (len(stamps), 8)")

    penalties = np.zeros(len(stamps), dtype=np.float64)
    counts = np.zeros(len(stamps), dtype=np.int64)
    active: deque[tuple[int, float]] = deque()
    error_sum = 0.0
    pending = 0
    for index, stamp in enumerate(stamps):
        decision = int(stamp)
        cutoff = decision - _LOOKBACK_MS
        completed_by = decision - _COMPLETION_MS
        while active and active[0][0] < cutoff:
            _, error = active.popleft()
            error_sum -= error
        if not active:
            error_sum = 0.0

        while pending < index and int(stamps[pending]) <= completed_by:
            past = int(stamps[pending])
            row = pending
            pending += 1
            if past < cutoff or (past % _DAY_MS) // _HOUR_MS not in _CONTEXT_HOURS:
                continue

            forecast = forecast_bp[row, _TARGETS]
            bought = entry[row, _TARGETS]
            sold = exit_price[row, _TARGETS]
            if not np.all(np.isfinite(forecast)):
                raise ValueError(
                    f"forecast_bp has non-finite target values at row {row}"
                )
            if not np.all(np.isfinite(bought) & (bought > 0)) or not np.all(
                np.isfinite(sold) & (sold > 0)
            ):
                raise ValueError(
                    f"entry and exit_price must be finite and positive at row {row}"
                )

            realized_bp = 10_000 * (sold.astype(np.longdouble) / bought - 1)
            error = float(np.clip(np.mean(forecast - realized_bp), -300, 300))
            active.append((past, error))
            error_sum += error

        counts[index] = len(active)
        penalties[index] = min(100.0, max(0.0, error_sum / (14 + len(active))))

    return penalties, counts
