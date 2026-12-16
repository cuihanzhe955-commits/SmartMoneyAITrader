import numpy as np
import pytest

from scripts import spot_tail_model as m


def test_adverse_uses_entry_and_inclusive_future_end_in_time_major_order():
    bars = np.full((493, 8), 100.0)
    bars[0, :] = 1.0
    bars[1, 0] = 200.0
    bars[2:242, 0] = 198.0
    bars[241, 1] = 98.0
    bars[242, :] = 1.0
    bars[251, 7] = 50.0
    bars[252:492, 7] = 51.0
    bars[252, 3] = 97.0

    actual = m.adverse(bars, np.array([0, 250]))

    np.testing.assert_allclose(
        actual, [100, 200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 300, 0, 0, 0, 0]
    )


@pytest.mark.parametrize(
    "idx", [np.array([1, 0]), np.array([0, 0]), np.array([2]), np.array([[0]])]
)
def test_adverse_rejects_invalid_indices(idx):
    with pytest.raises(ValueError):
        m.adverse(np.full((243, 8), 100.0), idx)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan])
def test_adverse_rejects_invalid_future_prices(invalid):
    bars = np.full((242, 8), 100.0)
    bars[77, 6] = invalid
    with pytest.raises(ValueError):
        m.adverse(bars, np.array([0]))


def test_adverse_rejects_wrong_asset_width():
    with pytest.raises(ValueError):
        m.adverse(np.full((242, 7), 100.0), np.array([0]))


def test_scale_is_bounded_and_increases_with_volatility():
    patches = np.zeros((4, 24, 6))
    # Closed-hour realised volatility is expressed in basis points in spot_patch_features.
    patches[:, :, 1] = np.array([0.0, 50.0, 200.0, 1000.0])[:, None]

    actual = m.scale(patches)

    assert actual.shape == (4,)
    assert np.issubdtype(actual.dtype, np.floating)
    assert np.all((actual >= 40) & (actual <= 600))
    assert np.all(np.diff(actual) >= 0)
    np.testing.assert_allclose(actual, [40.0, 100.0, 400.0, 600.0])


@pytest.mark.parametrize("patches", [np.zeros((2, 23, 6)), np.full((2, 24, 6), np.inf)])
def test_scale_rejects_wrong_shape_and_nonfinite_values(patches):
    with pytest.raises(ValueError):
        m.scale(patches)


def test_select_applies_cost_veto_and_risk_in_time_major_order():
    pred = np.full((5, 8), -10.0)
    risk = np.zeros_like(pred)
    extreme = np.zeros_like(pred)
    excess = np.zeros_like(pred)
    eligible = np.ones_like(pred, dtype=bool)
    eligible[:, [2, 4]] = False

    pred[0, 0] = 49.0
    pred[2, [2, 4]] = 500.0
    pred[2, [0, 1]] = [100.0, 75.0]
    risk[2, 0] = 0.8
    extreme[2, 0] = 0.25
    pred[3, [0, 1, 3]] = [70.0, 68.0, 73.0]
    risk[3, 0] = 0.8
    excess[3, 3] = 200.0
    pred[4, 7] = 61.7567693355
    risk[4, 7] = 0.6964414
    extreme[4, 7] = 0.35

    actual = m.select(
        *(vector.ravel() for vector in (pred, risk, extreme, excess, eligible))
    )

    expected = np.zeros(40, dtype=bool)
    expected[[17, 25]] = True
    assert actual.dtype == bool
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        (0, np.nan),
        (1, -0.01),
        (1, 1.01),
        (2, 0.01),
        (3, -0.01),
        (3, np.inf),
    ],
)
def test_select_rejects_invalid_forecast_components(argument, value):
    eligible = np.array([True, True, False, True, False, True, True, True])
    vectors = [np.zeros(8) for _ in range(4)]
    vectors[argument][0] = value

    with pytest.raises(ValueError):
        m.select(*vectors, eligible)


@pytest.mark.parametrize(
    "mask", [np.zeros(7, dtype=bool), np.zeros((1, 8), dtype=bool)]
)
def test_select_rejects_incompatible_mask_shapes(mask):
    with pytest.raises(ValueError):
        m.select(*(np.zeros(8) for _ in range(4)), mask)
