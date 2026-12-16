"""Synthetic coverage of the frozen calibration and scoring contracts."""

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from scripts.spot_regime_cal import apply, fit

_BLOCK_MS = 4 * 60 * 60 * 1000
_EXIT_MS = 241 * 60 * 1000


def _stamp(month, day=1):
    return int(datetime(2021, month, day, tzinfo=UTC).timestamp() * 1000)


def _rows(count=48):
    return (
        np.full(count, 10.0),
        np.full(count, 5.0),
        np.full(count, 10.0),
        np.zeros(count, dtype=int),
        _stamp(8) + np.arange(count, dtype=np.int64) * _BLOCK_MS,
    )


@pytest.mark.parametrize("timestamp", [_stamp(7, 31), _stamp(10) - _EXIT_MS, _stamp(10), _stamp(11)])
def test_fit_rejects_out_of_window_timestamps_even_for_nonpositive_scores(timestamp):
    pred, truth, scale, state, stamps = _rows()
    pred[-1] = 0.0
    stamps[-1] = timestamp
    with pytest.raises(ValueError, match="241-minute exits"):
        fit(pred, truth, scale, state, stamps)


def test_fit_accepts_last_decision_millisecond_before_exit_cutoff():
    pred, truth, scale, state, stamps = _rows()
    stamps[-1] = _stamp(10) - _EXIT_MS - 1
    assert fit(pred, truth, scale, state, stamps)["blocks"] == 48


def test_fit_counts_only_positive_blocks_and_requires_forty():
    pred, truth, scale, state, stamps = _rows(40)
    pred[-1] = 0.0
    with pytest.raises(ValueError, match="40 positive UTC blocks"):
        fit(pred, truth, scale, state, stamps)


def test_equal_block_mass_and_sparse_state_fallback():
    pred, truth, scale, state, stamps = _rows(40)
    state[-2] = -1
    state[-1] = 1
    truth[-2:] = 0.0
    coeff = fit(pred, truth, scale, state, stamps)

    expected_global = (38 * 0.5 + 2) / (40 + 2)
    expected_state_zero = (38 * 0.5 + 2 * expected_global) / (38 + 2)
    assert coeff["global"] == pytest.approx(expected_global)
    assert coeff["slopes"] == pytest.approx(
        {"-1": expected_global, "0": expected_state_zero, "1": expected_global}
    )
    assert coeff["state_blocks"] == {"-1": 1, "0": 38, "1": 1}
    assert coeff["state_rows"] == {"-1": 1, "0": 38, "1": 1}
    assert json.loads(json.dumps(coeff, allow_nan=False)) == coeff


def test_state_weights_are_recomputed_within_each_state():
    rows = _rows(40)
    rows[1][0] = 0.0
    rows[1][-1] = 5.0
    rows[3][-1] = -1
    rows[4][-1] = rows[4][0]

    # One shared block counts half per row globally and once for state 0.
    augmented = tuple(np.append(values, values[-2]) for values in rows[:-1]) + (
        np.append(rows[4], rows[4][-2] + _BLOCK_MS),
    )
    coeff = fit(*augmented)
    # 38 full blocks at 0.5, one shared block average of 0.25 globally.
    expected_global = (38 * 0.5 + 0.25 + 0.5 + 2) / (40 + 2)
    expected_state_zero = (39 * 0.5 + 2 * expected_global) / (40 + 2)
    assert coeff["global"] == pytest.approx(expected_global)
    assert coeff["slopes"]["0"] == pytest.approx(expected_state_zero)


def test_replicating_a_whole_utc_block_keeps_fitted_slopes():
    rows = _rows()
    rows[1][0] = 0.0
    rows[3][0] = -1
    rows[3][1:14] = -1
    rows[4][1] = rows[4][0]
    original = fit(*rows)
    replicated = fit(*(np.concatenate([values, np.tile(values[:2], 9)]) for values in rows))

    assert replicated["global"] == pytest.approx(original["global"])
    assert replicated["slopes"] == pytest.approx(original["slopes"])
    assert replicated["blocks"] == original["blocks"]
    assert replicated["state_blocks"] == original["state_blocks"]
    assert replicated["rows"] == original["rows"] + 18


def test_truth_clipping_and_slope_bounds():
    pred, truth, scale, state, stamps = _rows()
    pred[:] = 100.0
    truth[:] = 1e300
    coeff = fit(pred, truth, scale, state, stamps)
    clamped = fit(pred, np.full(48, 50.0), scale, state, stamps)
    assert coeff == clamped
    assert coeff["global"] == pytest.approx((48 * 10 * 5 + 2) / (48 * 10**2 + 2))

    pred[:] = 10.0
    assert fit(pred, truth, scale, state, stamps)["global"] == 1.0
    assert fit(pred, -truth, scale, state, stamps)["global"] == 0.0
    pred[:] = 1e300
    assert np.isfinite(fit(pred, truth, scale, state, stamps)["global"])


def test_apply_preserves_nonpositive_rows_and_does_not_mutate_inputs():
    pred = np.array([-8, 0, 8, 8, 8])
    state = np.array([-1, 0, -1, 0, 1])
    coeff = {"global": 0.5, "slopes": {"-1": 0.25, "0": 0.5, "1": 1.0}}
    actual = apply(pred, state, coeff)
    np.testing.assert_array_equal(actual, [-8.0, 0.0, 2.0, 4.0, 8.0])
    np.testing.assert_array_equal(pred, [-8, 0, 8, 8, 8])
    assert actual.dtype == float
    assert not np.shares_memory(actual, pred)


@pytest.mark.parametrize("bad_slope", [float("nan"), float("inf"), -0.1, 1.1])
def test_apply_rejects_invalid_slope(bad_slope):
    coeff = {"global": 0.2, "slopes": {"-1": 0.5, "0": bad_slope, "1": 0.5}}
    with pytest.raises(ValueError, match="within"):
        apply(np.array([5.0]), np.array([0]), coeff)


@pytest.mark.parametrize(
    ("index", "invalid", "match"),
    [
        (0, np.array([[1.0]]), "one-dimensional"),
        (1, np.array([np.inf]), "finite"),
        (2, np.full(48, 4.99), "scale must be within"),
        (3, np.full(48, 2), "state must contain"),
        (4, np.zeros(48), "integer"),
    ],
)
def test_fit_rejects_invalid_inputs(index, invalid, match):
    inputs = list(_rows())
    inputs[index] = invalid
    with pytest.raises(ValueError, match=match):
        fit(*inputs)
