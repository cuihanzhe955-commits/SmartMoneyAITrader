"""Tests for the spot entry rules and the twelve-hour holding period."""

import numpy as np
import pytest

from scripts.spot_spread_policy import schedule

HOUR_MS = 3_600_000


def panel(hours):
    stamps = np.array(hours, dtype=np.int64) * HOUR_MS
    allowed = np.zeros((len(stamps), 8), dtype=bool)
    ranking = np.zeros(allowed.shape)
    confirmed = np.zeros_like(allowed)
    return stamps, allowed, ranking, confirmed


def test_solo_requires_confirmation_for_the_eligible_asset():
    stamps, allowed, ranking, confirmed = panel([0, 4, 16])
    allowed[0, 0] = allowed[1, 1] = allowed[2, 3] = True
    confirmed[0, 7] = True
    confirmed[1, 1] = confirmed[2, 3] = True

    entries = schedule(stamps, allowed, ranking, confirmed)

    assert entries.shape == allowed.shape
    assert entries.dtype == np.bool_
    np.testing.assert_array_equal(np.argwhere(entries), [[1, 1], [2, 3]])


def test_multiple_candidates_rank_only_allowed_and_use_lowest_index_for_tie():
    stamps, allowed, ranking, confirmed = panel([0, 12])
    allowed[:, [1, 3, 5]] = True
    confirmed[:, 5] = True
    ranking[:, [1, 3, 5]] = [[-3.0, -1.0, -2.0], [4.0, 4.0, 2.0]]

    expected = schedule(stamps, allowed, ranking, confirmed)
    np.testing.assert_array_equal(np.argwhere(expected), [[0, 3], [1, 1]])
    ranking[~allowed] = np.finfo(np.float64).max
    np.testing.assert_array_equal(
        schedule(stamps, allowed, ranking, confirmed), expected
    )


def test_hold_blocks_overlapping_entries_and_allows_exactly_twelve_hours():
    stamps, allowed, ranking, confirmed = panel([0, 4, 8, 12, 16, 24])
    allowed[:, [0, 7]] = True
    ranking[:, 7] = [1, 10, 20, 2, 100, 3]

    entries = schedule(stamps, allowed, ranking, confirmed)

    np.testing.assert_array_equal(np.argwhere(entries), [[0, 7], [3, 7], [5, 7]])


def test_future_rows_cannot_change_earlier_entries():
    stamps, allowed, ranking, confirmed = panel([0, 4, 8, 12, 16])
    allowed[0, 3] = True
    confirmed[0, 3] = True
    values = (stamps, allowed, ranking, confirmed)
    prefix = schedule(*(item[:3] for item in values))
    np.testing.assert_array_equal(np.argwhere(prefix), [[0, 3]])

    allowed[3:, [0, 1]] = True
    ranking[3:, 1] = 1000.0
    confirmed[3:, :] = True
    full = schedule(*values)
    np.testing.assert_array_equal(full[:3], prefix)
    np.testing.assert_array_equal(np.argwhere(full), [[0, 3], [3, 1]])


@pytest.mark.parametrize(
    "invalid",
    [
        "negative_time",
        "duplicate_time",
        "decreasing_time",
        "off_grid_time",
        "float_time",
        "allowed_shape",
        "allowed_type",
        "context_trade",
        "confirmed_shape",
        "confirmed_type",
        "ranking_shape",
        "ranking_nan",
        "ranking_inf",
    ],
)
def test_invalid_panel_is_rejected(invalid):
    stamps, allowed, ranking, confirmed = panel([0, 4, 8])
    if invalid == "negative_time":
        stamps[0] = -4 * HOUR_MS
    elif invalid == "duplicate_time":
        stamps[1] = stamps[0]
    elif invalid == "decreasing_time":
        stamps[1:] = stamps[1:][::-1]
    elif invalid == "off_grid_time":
        stamps[1] = 5 * HOUR_MS
    elif invalid == "float_time":
        stamps = stamps.astype(np.float64)
    elif invalid == "allowed_shape":
        allowed = allowed[:, :7]
    elif invalid == "allowed_type":
        allowed = allowed.astype(np.int64)
    elif invalid == "context_trade":
        allowed[0, 2] = True
    elif invalid == "confirmed_shape":
        confirmed = confirmed[:-1]
    elif invalid == "confirmed_type":
        confirmed = confirmed.astype(np.int64)
    elif invalid == "ranking_shape":
        ranking = ranking[:, 0]
    elif invalid == "ranking_nan":
        ranking[0, 0] = np.nan
    elif invalid == "ranking_inf":
        ranking[0, 0] = np.inf
    with pytest.raises(ValueError):
        schedule(stamps, allowed, ranking, confirmed)
