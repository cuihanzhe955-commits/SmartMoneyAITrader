"""Causal BTC/ETH hourly context and separately aligned offline targets."""

import operator

import numpy as np

HOUR_MS = 3_600_000
CONTEXT_DELAY_MS = 900_000
SPANS = (1, 4, 12, 24, 72, 168)
HISTORY = SPANS[-1]
BP = 10_000


def _validate_closes(closes):
    values = np.asarray(closes)
    if values.ndim != 2 or values.shape[1] != 2 or values.dtype.kind not in "fiu":
        raise ValueError("closes must be a numeric array of shape (N, 2)")
    values = values.astype(np.float64, copy=False)
    if np.isinf(values).any() or (values <= 0).any():
        raise ValueError("closes must be positive finite values or NaN")
    return values


def _complete_windows(values, width):
    missing = np.isnan(values).any(axis=1)
    count = np.pad(np.cumsum(missing, dtype=np.int64), (1, 0))
    return count[width:] == count[:-width]


def _prefix_squares(returns):
    return np.pad(np.cumsum(np.square(returns), axis=0), ((1, 0), (0, 0)))


def context(closes):
    """Return float32 features, int8 regime, and a complete-history mask.

    Column order is span, then BTC/ETH, then trend, volatility, downside,
    and signed drawdown. Span windows include both closing-price endpoints.
    """
    values = _validate_closes(closes)
    rows = len(values)
    features = np.zeros((rows, len(SPANS) * 2 * 4), dtype=np.float32)
    regime = np.zeros(rows, dtype=np.int8)
    valid = np.zeros(rows, dtype=bool)
    if rows <= HISTORY:
        return features, regime, valid

    valid[HISTORY:] = _complete_windows(values, HISTORY + 1)
    if not valid.any():
        return features, regime, valid

    logs = np.log(values)
    returns = np.diff(logs, axis=0) * BP
    # Exclude undefined returns from prefix sums. The complete-window mask
    # independently disables every feature window affected by a missing close.
    returns[np.isnan(returns)] = 0.0
    squares = _prefix_squares(returns)
    downside_squares = _prefix_squares(np.minimum(returns, 0.0))
    current = logs[HISTORY:]
    for column, span in enumerate(SPANS):
        start = HISTORY - span
        change = (current - logs[start:-span]) * BP
        energy = squares[HISTORY:] - squares[start:-span]
        downside_energy = downside_squares[HISTORY:] - downside_squares[start:-span]
        norm = np.sqrt(energy) + 1.0
        rms = np.sqrt(energy / span)
        downside = np.sqrt(downside_energy / span) / (rms + 1.0)
        windows = np.lib.stride_tricks.sliding_window_view(logs, span + 1, axis=0)
        drawdown = (current - windows[start:].max(axis=-1)) * BP / norm
        block = np.stack((change / norm, np.log1p(rms) / 4.0, downside, drawdown), axis=-1)
        features[HISTORY:, 8 * column : 8 * (column + 1)] = np.clip(
            block.reshape(-1, 8), -8.0, 8.0
        )

    market = returns.mean(axis=1, keepdims=True)
    market_squares = _prefix_squares(market)[:, 0]
    market_energy = market_squares[HISTORY:] - market_squares[:-HISTORY]
    market_change = ((current - logs[:-HISTORY]) * BP).mean(axis=1)
    score = market_change / (np.sqrt(market_energy) + 1.0)
    regime[HISTORY:] = np.where(np.abs(score) > 0.75, np.sign(score), 0)
    features[~valid] = 0
    regime[~valid] = 0
    return features, regime, valid


def context_indices(stamps_ms, origin_ms):
    """Index the last hourly close known 15 minutes before each decision close."""
    origin = operator.index(origin_ms)
    if origin % HOUR_MS:
        raise ValueError("origin_ms must be aligned to an exact UTC hour")
    stamps = np.asarray(stamps_ms)
    if stamps.ndim != 1 or (stamps.size and stamps.dtype.kind not in "iu"):
        raise ValueError("stamps_ms must be a vector of integer Unix milliseconds")
    if stamps.dtype.kind == "u" and (stamps > np.iinfo(np.int64).max).any():
        raise ValueError("stamps_ms must fit in int64")
    if not np.iinfo(np.int64).min <= origin <= np.iinfo(np.int64).max:
        raise ValueError("origin_ms must fit in int64")

    stamp_hours, within_hour = np.divmod(stamps.astype(np.int64, copy=False), HOUR_MS)
    return stamp_hours - origin // HOUR_MS - 1 - (within_hour < CONTEXT_DELAY_MS)


def market_targets(closes):
    """Return equal-weight gross bp from closes[i+1] to closes[i+5]."""
    values = _validate_closes(closes)
    gross_bp = np.zeros(len(values), dtype=np.float64)
    valid = np.zeros(len(values), dtype=bool)
    if len(values) >= 6:
        valid[:-5] = _complete_windows(values, 6)
        indices = np.flatnonzero(valid)
        simple_returns = values[indices + 5] / values[indices + 1] - 1.0
        gross_bp[indices] = simple_returns.mean(axis=1) * BP
    return gross_bp, valid
