import numpy as np
import pytest

from scripts.spot_regime_context import (
    CONTEXT_DELAY_MS,
    HOUR_MS,
    SPANS,
    context,
    context_indices,
    market_targets,
)


def _prices(rows, slope=0.001):
    hours = np.arange(rows)
    return np.exp(hours[:, None] * np.array([slope, slope * 2])) * [50_000, 3000]


@pytest.mark.parametrize(("slope", "expected_regime"), [(0.001, 1), (-0.001, -1), (0, 0)])
def test_context_coverage_and_regime(slope, expected_regime):
    prices = _prices(181, slope)
    original = prices.copy()
    features, regime, valid = context(prices)
    assert features.shape == (181, 48)
    assert features.dtype == np.float32
    assert regime.dtype == np.int8
    assert valid.dtype == bool
    np.testing.assert_array_equal(np.flatnonzero(valid), np.arange(168, 181))
    np.testing.assert_array_equal(features[:168], 0)
    np.testing.assert_array_equal(regime[:168], 0)
    np.testing.assert_array_equal(regime[168:], expected_regime)
    np.testing.assert_array_equal(prices, original)
    if slope == 0:
        np.testing.assert_array_equal(features, 0)


def test_context_matches_direct_trailing_formulas():
    hours = np.arange(210)
    logs = np.column_stack(
        (10 + 0.003 * np.sin(hours / 4), 8 - 0.0001 * hours + 0.005 * np.cos(hours / 8))
    )
    prices = np.exp(logs)
    features, regime, valid = context(prices)
    row = 192
    expected = []
    for span in SPANS:
        for asset in range(2):
            window = np.log(prices[row - span : row + 1, asset])
            returns = np.diff(window) * 10_000
            norm = np.sqrt(np.sum(returns**2)) + 1
            rms = np.sqrt(np.mean(returns**2))
            expected.extend(
                [
                    returns.sum() / norm,
                    np.log1p(rms) / 4,
                    np.sqrt(np.mean(np.minimum(returns, 0) ** 2)) / (rms + 1),
                    (window[-1] - window.max()) * 10_000 / norm,
                ]
            )
    market = (np.diff(np.log(prices[row - 168 : row + 1]), axis=0) * 10_000).mean(axis=1)
    score = market.sum() / (np.linalg.norm(market) + 1)
    assert valid[row]
    assert regime[row] == (np.sign(score) if abs(score) > 0.75 else 0)
    np.testing.assert_allclose(features[row], np.clip(expected, -8, 8), rtol=1e-6, atol=1e-7)


def test_context_never_bridges_a_missing_hour_or_uses_a_future_close():
    prices = _prices(370)
    prices[176, 1] = np.nan
    features, regime, valid = context(prices)
    expected = np.r_[np.arange(168, 176), np.arange(345, 370)]
    np.testing.assert_array_equal(np.flatnonzero(valid), expected)
    np.testing.assert_array_equal(features[~valid], 0)
    np.testing.assert_array_equal(regime[~valid], 0)

    cutoff = 352
    altered = prices.copy()
    altered[cutoff + 1 :] *= 0.1
    altered[cutoff + 2] = np.nan
    for baseline, changed, truncated in zip(
        (features, regime, valid),
        context(altered),
        context(prices[: cutoff + 1]),
    ):
        np.testing.assert_array_equal(baseline[: cutoff + 1], changed[: cutoff + 1])
        np.testing.assert_array_equal(baseline[: cutoff + 1], truncated)


@pytest.mark.parametrize("rows", [0, 5, 168])
def test_short_history_disables_context(rows):
    features, regime, valid = context(_prices(rows))
    assert features.shape == (rows, 48)
    assert regime.shape == valid.shape == (rows,)
    assert not features.any()
    assert not regime.any()
    assert not valid.any()


def test_context_indices_close_boundary_and_negative_offsets():
    origin = 100 * HOUR_MS
    offsets = [
        -HOUR_MS,
        0,
        CONTEXT_DELAY_MS,
        HOUR_MS + CONTEXT_DELAY_MS - 1,
        HOUR_MS + CONTEXT_DELAY_MS,
        9 * HOUR_MS + CONTEXT_DELAY_MS,
    ]
    indices = context_indices(origin + np.asarray(offsets), origin)
    assert indices.dtype == np.int64
    np.testing.assert_array_equal(indices, [-3, -2, -1, -1, 0, 8])
    assert context_indices([], origin).dtype == np.int64
    with pytest.raises(ValueError, match="aligned"):
        context_indices([origin], origin + 1)


def test_market_targets_require_every_bar_and_use_four_forward_hours():
    prices = _prices(16)
    prices[7, 0] = np.nan
    gross_bp, valid = market_targets(prices)
    expected_indices = np.array([0, 1, 8, 9, 10])
    np.testing.assert_array_equal(np.flatnonzero(valid), expected_indices)
    np.testing.assert_array_equal(gross_bp[~valid], 0)
    expected = ((prices[expected_indices + 5] / prices[expected_indices + 1]) - 1).mean(axis=1)
    np.testing.assert_allclose(gross_bp[valid], expected * 10_000)
    complete_bp, complete_valid = market_targets(_prices(6))
    np.testing.assert_array_equal(np.flatnonzero(complete_valid), [0])
    assert complete_bp[0] > 0
    short_bp, short_valid = market_targets(_prices(5))
    assert not short_bp.any()
    assert not short_valid.any()


@pytest.mark.parametrize(
    "bad",
    [[1, 2], [[1, 2, 3]], [[1, np.inf]], [[0, 1]], [[1, -1]], [["1", "2"]]],
)
@pytest.mark.parametrize("function", [context, market_targets])
def test_invalid_closes_are_rejected(function, bad):
    with pytest.raises(ValueError):
        function(bad)
