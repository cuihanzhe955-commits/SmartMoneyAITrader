"""Fit a positive-score slope on frozen UTC decision-close blocks."""

from datetime import UTC, datetime
from numbers import Real

import numpy as np

_BLOCK_MS = 4 * 60 * 60 * 1000
_EXIT_MS = 241 * 60 * 1000
_START_MS = int(datetime(2021, 8, 1, tzinfo=UTC).timestamp() * 1000)
_END_MS = int(datetime(2021, 10, 1, tzinfo=UTC).timestamp() * 1000)
_STATES = (-1, 0, 1)
_RIDGE = 2.0


def _real_vector(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a one-dimensional real array")
    with np.errstate(over="ignore"):
        values = values.astype(float, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _integer_vector(values, size, name):
    values = np.asarray(values)
    if values.shape != (size,) or values.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array matching pred")
    return values


def _state_vector(state, size):
    state = _integer_vector(state, size, "state")
    if not np.all(np.isin(state, _STATES)):
        raise ValueError("state must contain only -1, 0, or 1")
    return state


def _block_weights(blocks):
    _, inverse, counts = np.unique(blocks, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse], int(counts.size)


def _slope(x, y, weights, target):
    # Algebraic rescaling avoids overflow in the squared predictor.
    normalizer = max(1.0, float(np.max(x)))
    normalized = x / normalizer
    scaled_ridge = _RIDGE / normalizer / normalizer
    numerator = np.dot(weights * normalized, y) / normalizer + scaled_ridge * target
    denominator = np.dot(weights * normalized, normalized) + scaled_ridge
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def fit(pred, truth, scale, state, stamps):
    """Return slopes and positive-row support for the fixed calibration window."""
    pred = _real_vector(pred, "pred")
    truth = _real_vector(truth, "truth")
    scale = _real_vector(scale, "scale")
    state = _state_vector(state, pred.size)
    stamps = _integer_vector(stamps, pred.size, "stamps")

    if truth.shape != pred.shape or scale.shape != pred.shape:
        raise ValueError("truth and scale must match pred")
    if np.any((scale < 5.0) | (scale > 600.0)):
        raise ValueError("scale must be within [5, 600] bps")
    if np.any((stamps < _START_MS) | (stamps >= _END_MS - _EXIT_MS)):
        raise ValueError("all decisions and their 241-minute exits must be in Aug–Sep 2021")

    positive = pred > 0.0
    x = pred[positive] / scale[positive]
    y = np.clip(truth[positive] / scale[positive], -5.0, 5.0)
    state = state[positive]
    blocks = stamps[positive] // _BLOCK_MS

    weights, block_count = _block_weights(blocks)
    if block_count < 40:
        raise ValueError("at least 40 positive UTC blocks are required")
    global_slope = _slope(x, y, weights, 1.0)

    slopes = {}
    state_blocks = {}
    state_rows = {}
    for regime in _STATES:
        key = str(regime)
        mask = state == regime
        local_weights, local_count = _block_weights(blocks[mask])
        state_blocks[key] = local_count
        state_rows[key] = int(np.count_nonzero(mask))
        slopes[key] = (
            _slope(x[mask], y[mask], local_weights, global_slope)
            if local_count >= 12
            else global_slope
        )
    return {
        "global": global_slope,
        "slopes": slopes,
        "blocks": block_count,
        "rows": int(x.size),
        "state_blocks": state_blocks,
        "state_rows": state_rows,
    }


def _validated_slope(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} slope must be finite and within [0, 1]")
    return float(value)


def apply(pred, state, coeff):
    """Apply the fitted state slopes to positive scores in a new float array."""
    pred = _real_vector(pred, "pred")
    state = _state_vector(state, pred.size)
    if not isinstance(coeff, dict) or not isinstance(coeff.get("slopes"), dict):
        raise TypeError("coeff must contain global and state slopes")
    _validated_slope(coeff.get("global"), "global")
    slopes = {
        regime: _validated_slope(coeff["slopes"].get(str(regime)), str(regime))
        for regime in _STATES
    }

    calibrated = pred.copy()
    for regime, slope in slopes.items():
        mask = (pred > 0.0) & (state == regime)
        calibrated[mask] *= slope
    return calibrated
