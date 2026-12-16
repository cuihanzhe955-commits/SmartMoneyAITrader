"""Synthetic regressions for the offline severity-model feature and selection rules."""

import numpy as np
import pytest

from scripts import spot_netprofit_train as economics
from scripts import spot_patch_features as patch
from scripts import spot_severity_model as severity
from scripts import spot_tail_model as tail

WIDTH = 8
NORM = {"mean": [0] * 6, "std": [1] * 6}


def hourly_data():
    rng = np.random.default_rng(238)
    raw = rng.normal(size=(2 * WIDTH, 24, 6)).astype(np.float32)
    raw[:, :, 0] *= 40
    raw[:, :, 1] = 55 + np.abs(raw[:, :, 1]) * 10
    return raw


def test_input_geometry_preserves_existing_features_and_builds_market_context():
    raw = hourly_data()
    legacy, expected_scale = tail.inputs(raw, NORM)

    packed, scale = severity.inputs(raw, NORM)

    assert packed.shape == (len(raw), 174)
    assert packed.dtype == np.float32
    assert np.isfinite(packed).all()
    np.testing.assert_array_equal(
        packed[:, :144], patch.normalize(raw, NORM).reshape(len(raw), 144)
    )
    np.testing.assert_array_equal(packed[:, 144:154], legacy[:, 0, 6:])
    np.testing.assert_array_equal(scale, expected_scale)
    market = packed[:, 154:166].reshape(2, WIDTH, 12)
    np.testing.assert_array_equal(market, np.repeat(market[:, :1], WIDTH, axis=1))
    assert np.any(market[0, 0] != market[1, 0])


def test_features_from_prior_rows_are_invariant_to_later_rows():
    raw = hourly_data()
    original, original_scale = severity.inputs(raw, NORM)
    raw[WIDTH:, :, 0] += 90
    raw[WIDTH:, :, 1] += 45

    changed, changed_scale = severity.inputs(raw, NORM)

    np.testing.assert_array_equal(changed[:WIDTH], original[:WIDTH])
    np.testing.assert_array_equal(changed_scale[:WIDTH], original_scale[:WIDTH])
    assert np.any(changed[WIDTH:] != original[WIDTH:])


@pytest.mark.parametrize("hour", [0, 23])
def test_added_local_features_respond_to_asset_first_and_last_hour(hour):
    raw = hourly_data()
    original, _ = severity.inputs(raw, NORM)
    raw[1, hour, [0, 4, 5]] += [125, 1.5, -2]

    changed, _ = severity.inputs(raw, NORM)

    assert np.any(changed[1, 166:] != original[1, 166:])
    np.testing.assert_array_equal(changed[0, 166:], original[0, 166:])


@pytest.mark.parametrize(
    "shape", [(8, 24), (8, 23, 6), (8, 24, 5), (9, 24, 6), (0, 24, 6)]
)
def test_inputs_reject_bad_shapes(shape):
    with pytest.raises(ValueError):
        severity.inputs(np.zeros(shape), NORM)


@pytest.mark.parametrize(("col", "bad_value"), [(0, np.nan), (4, np.inf), (1, -1.0)])
def test_inputs_reject_bad_values(col, bad_value):
    raw = hourly_data()
    raw[0, 0, col] = bad_value
    with pytest.raises(ValueError):
        severity.inputs(raw, NORM)


def test_environment_uses_btc_eth_mean_and_includes_exact_boundaries_in_middle():
    y = np.zeros((5, WIDTH), dtype=float)
    y[:, 2] = [-70, -70, 20, 55, 80]
    y[:, 4] = [-32, -30, 40, 45, 22]
    y[:, 0] = [5_000, -5_000, 1_000, -1_000, -5_000]
    expected = np.repeat([0, 1, 1, 1, 2], WIDTH)

    labels = severity.environment(y.ravel())

    assert labels.shape == (y.size,)
    assert np.issubdtype(labels.dtype, np.integer)
    np.testing.assert_array_equal(labels, expected)
    y[3, 0] = 500_000
    y[4, 2] = -300
    changed = severity.environment(y.ravel())
    np.testing.assert_array_equal(changed[: 4 * WIDTH], expected[: 4 * WIDTH])
    np.testing.assert_array_equal(changed[4 * WIDTH :], np.zeros(WIDTH, dtype=int))


@pytest.mark.parametrize(
    "y", [np.zeros(9), np.zeros((1, WIDTH)), np.full(WIDTH, np.nan)]
)
def test_environment_rejects_partial_nonflat_or_nonfinite_labels(y):
    with pytest.raises(ValueError):
        severity.environment(y)


def test_select_blends_gross_then_applies_exact_cost_and_can_only_withhold():
    size = 6 * WIDTH
    eligible = np.zeros(size, dtype=bool)
    selected = np.array([0, 9, 17, 27, 37])
    eligible[selected] = True
    target = np.full(size, 200.0)
    target[17] = economics.BREAK_EVEN - 1e-7
    target[27] = economics.BREAK_EVEN + 1e-7
    old_pred = target - 15
    fresh_pred = target + 15
    extreme = np.zeros(size)
    extreme[9] = 0.25
    extreme[37] = np.nextafter(0.25, 0.0)
    args = (eligible, old_pred, fresh_pred, extreme)
    snapshots = [value.copy() for value in args]

    flag, blended_gross, blended_net = severity.select(*args)

    assert flag.dtype == np.dtype(bool)
    np.testing.assert_array_equal(np.flatnonzero(flag), [0, 27, 37])
    np.testing.assert_allclose(blended_gross, target, rtol=0, atol=1e-12)
    expected_net = economics.after_cost(0.5 * (old_pred + fresh_pred), economics.SLIP)
    np.testing.assert_array_equal(blended_net, expected_net)
    assert blended_net[17] < 0 < blended_net[27]
    assert not (flag & ~eligible).any()
    for actual, snapshot in zip(args, snapshots):
        np.testing.assert_array_equal(actual, snapshot)


@pytest.mark.parametrize("slots", [[2], [4], [0, 1]])
def test_select_rejects_context_purchase_or_multiple_candidates(slots):
    eligible = np.zeros(WIDTH, dtype=bool)
    eligible[slots] = True
    with pytest.raises(ValueError):
        severity.select(
            eligible, np.full(WIDTH, 200.0), np.full(WIDTH, 200.0), np.zeros(WIDTH)
        )


@pytest.mark.parametrize(
    ("index", "replacement"),
    [
        (0, np.zeros(WIDTH, dtype=int)),
        (0, np.zeros(WIDTH + 1, dtype=bool)),
        (1, np.full(WIDTH, np.nan)),
        (2, np.zeros((1, WIDTH))),
        (3, np.zeros(WIDTH - 1)),
        (3, np.full(WIDTH, np.inf)),
        (3, np.full(WIDTH, -0.01)),
        (3, np.full(WIDTH, 1.01)),
    ],
)
def test_select_rejects_invalid_inputs(index, replacement):
    args = [
        np.zeros(WIDTH, dtype=bool),
        np.zeros(WIDTH),
        np.zeros(WIDTH),
        np.zeros(WIDTH),
    ]
    args[index] = replacement
    with pytest.raises(ValueError):
        severity.select(*args)
