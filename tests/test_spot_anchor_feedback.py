import numpy as np
import pytest

from scripts.spot_anchor_feedback import correction

HOUR = 3_600_000
DAY = 24 * HOUR
TARGETS = [0, 1, 3, 5, 6, 7]


def inputs(hours):
    stamps = np.asarray(hours, dtype=np.int64) * HOUR
    forecast = np.full((len(stamps), 8), 150.0)
    entry = np.full_like(forecast, 100.0)
    return stamps, forecast, entry, entry.copy()


def test_embargo_and_adjacent_execution_windows():
    stamps, forecast, entry, exits = inputs([4, 16, 20, 28, 32])
    exits[0, TARGETS] = 101
    forecast[1, TARGETS] = 90
    for values in (forecast, entry, exits):
        values[:, [2, 4]] = np.nan
        values[2:] = np.nan
        values.setflags(write=False)
    stamps.setflags(write=False)

    penalty, counts = correction(stamps, forecast, entry, exits)

    # The 16:00 decision is one minute before the 04:00 window completes.
    # The next day's 04:00 decision likewise precedes the 16:00 completion.
    np.testing.assert_array_equal(counts, [0, 0, 1, 1, 2])
    np.testing.assert_allclose(penalty, [0, 0, 50 / 15, 50 / 15, 140 / 16])
    assert counts.dtype == np.int64
    assert penalty.dtype == np.float64


def test_inclusive_28_day_cutoff_and_stale_removal():
    stamps, forecast, entry, exits = inputs(
        [4, 16, 28 * 24 + 4, 28 * 24 + 8, 28 * 24 + 20]
    )
    penalty, counts = correction(stamps, forecast, entry, exits)

    np.testing.assert_array_equal(counts, [0, 0, 2, 1, 1])
    np.testing.assert_allclose(penalty, [0, 0, 300 / 16, 150 / 15, 150 / 15])


def test_signed_error_clips_before_shrinkage_and_penalty_clips_after():
    stamps, forecast, entry, exits = inputs(np.arange(4, 125, 12))
    forecast[:] = 900
    forecast[1] = -900
    penalty, counts = correction(stamps, forecast, entry, exits)

    np.testing.assert_array_equal(counts, [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    np.testing.assert_allclose(
        penalty[[2, 3, 4, 9, 10]], [300 / 15, 0, 300 / 17, 1800 / 22, 2100 / 23]
    )

    forecast[1] = 900
    penalty, _ = correction(stamps, forecast, entry, exits)
    assert penalty[-1] == 100
    forecast[:] = -900
    penalty, _ = correction(stamps, forecast, entry, exits)
    np.testing.assert_array_equal(penalty, np.zeros(len(stamps)))


def test_clips_the_mean_across_symbols_instead_of_each_symbol():
    stamps, forecast, entry, exits = inputs([4, 20])
    forecast[0, TARGETS] = [900, -300, 0, 0, 0, 0]

    penalty, counts = correction(stamps, forecast, entry, exits)

    np.testing.assert_array_equal(counts, [0, 1])
    np.testing.assert_allclose(penalty, [0, 100 / 15])


def test_gaps_do_not_validate_stale_unseen_or_non_context_rows():
    stamps, forecast, entry, exits = inputs([4, 8, 29 * 24 + 4, 29 * 24 + 20])
    for values in (forecast, entry, exits):
        values[[0, 1, 3]] = np.nan

    penalty, counts = correction(stamps, forecast, entry, exits)

    np.testing.assert_array_equal(counts, [0, 0, 0, 1])
    np.testing.assert_allclose(penalty, [0, 0, 0, 150 / 15])


@pytest.mark.parametrize(
    ("array", "value", "match"),
    [
        (1, np.nan, "forecast_bp"),
        (1, np.inf, "forecast_bp"),
        (2, 0, "finite and positive"),
        (2, np.inf, "finite and positive"),
        (3, -1, "finite and positive"),
        (3, np.nan, "finite and positive"),
    ],
)
def test_invalid_consumed_target(array, value, match):
    data = inputs([4, 16, 20])
    data[array][0, 7] = value
    correction(*(values[:2] for values in data))
    with pytest.raises(ValueError, match=match):
        correction(*data)


@pytest.mark.parametrize("hours", [[4, 12, 8], [4, 4, 8], [4, 17, 20]])
def test_rejects_bad_clock(hours):
    with pytest.raises(ValueError, match="strictly increasing"):
        correction(*inputs(hours))


def test_validates_array_structure_even_when_no_rows_are_eligible():
    stamps, forecast, entry, exits = inputs([4])
    with pytest.raises(ValueError, match="int64"):
        correction(stamps.astype(float), forecast, entry, exits)
    with pytest.raises(ValueError, match="forecast_bp"):
        correction(stamps, forecast[:, :-1], entry, exits)
    with pytest.raises(ValueError, match="entry"):
        correction(stamps, forecast, entry.astype(complex), exits)
    for result in correction(*inputs([])):
        assert result.shape == (0,)


def test_prefix_invariance_with_unavailable_future_outcomes():
    data = inputs(np.arange(0, 121, 4))
    full = correction(*data)
    for length in (1, 4, 16, len(data[0])):
        prefix = [values[:length].copy() for values in data]
        last = prefix[0][-1]
        immature = prefix[0] + 721 * 60_000 > last
        for values in prefix[1:]:
            values[immature] = np.nan

        for actual, expected in zip(correction(*prefix), full, strict=True):
            np.testing.assert_array_equal(actual, expected[:length])


def test_matches_independent_slow_reference_with_randomized_gaps_and_returns():
    rng = np.random.default_rng(1401)
    grid = np.arange(-54 * 24, 90 * 24, 4)
    stamps, forecast, entry, exits = inputs(grid[rng.random(len(grid)) > 0.32])
    forecast[:] = rng.normal(70, 450, forecast.shape)
    entry[:] = rng.uniform(1, 200, entry.shape)
    exits[:] = entry * rng.uniform(0.85, 1.15, exits.shape)

    expected_counts = []
    expected_penalty = []
    for decision in stamps:
        errors = []
        for past, predictions, buys, sells in zip(
            stamps, forecast, entry, exits, strict=True
        ):
            age_minutes = (int(decision) - int(past)) // 60_000
            hour = int(past) // 3_600_000 % 24
            if 721 <= age_minutes <= 28 * 1440 and hour in (4, 16):
                returns = [10_000 * (sells[col] / buys[col] - 1) for col in TARGETS]
                residual = (
                    sum(
                        predictions[col] - ret
                        for col, ret in zip(TARGETS, returns, strict=True)
                    )
                    / 6
                )
                errors.append(max(-300, min(300, residual)))
        expected_counts.append(len(errors))
        expected_penalty.append(max(0, min(100, sum(errors) / (14 + len(errors)))))

    penalty, counts = correction(stamps, forecast, entry, exits)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_allclose(penalty, expected_penalty, atol=1e-10)
