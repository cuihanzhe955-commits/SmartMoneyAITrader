"""Unique payoff windows and a sampler that cannot see the current bar."""

import numpy as np
import pytest

from scripts import spot_quality_clock as clock


def test_bridge_is_contiguous_and_excludes_the_monthly_decision():
    n = 28 * 1440
    x = np.broadcast_to(np.arange(n)[:, None], (n, 8))
    y = x + n
    current = n * clock.MINUTE
    stitched, origin = clock.bridge(x, y, 0, current)
    idx = clock.boundaries(
        origin, current - 960 * clock.MINUTE, current + 4560 * clock.MINUTE
    )
    np.testing.assert_array_equal(stitched[idx, 0], n + np.arange(16) * 240)
    assert np.all(np.diff(stitched[:, 0]) == 1)
    assert idx[-1] + 721 < len(stitched)
    assert origin + int(idx[0]) * clock.MINUTE == current
    assert np.array_equal(stitched[: idx[0]], x[-4560:])
    # First unseen quote has no effect on the input prefix.
    y[0] = 0
    again, _ = clock.bridge(x, y, 0, current)
    np.testing.assert_array_equal(again[: idx[0]], stitched[: idx[0]])
    assert again[idx[0], 0] != stitched[idx[0], 0]


def test_clock_rejects_missing_minutes_and_leaking_paths():
    x = np.ones((28 * 1440, 8))
    now = len(x) * clock.MINUTE
    with pytest.raises(ValueError):
        clock.bridge(x[:-1], x, 0, now)
    with pytest.raises(ValueError):
        clock.bridge(x, x[:4559], 0, now)
    with pytest.raises(ValueError):
        clock.boundaries(
            now - clock.PREFIX * clock.MINUTE,
            now - 720 * clock.MINUTE,
            now + clock.PREFIX * clock.MINUTE,
        )


@pytest.mark.parametrize(
    "extra", [[0], [720], [1250], [2401], [-1], [960, 960], [960, 1200, 1201]]
)
def test_clock_rejects_overlap_outside_or_duplicate(extra):
    primary = np.array([0, 1920]) * clock.MINUTE
    with pytest.raises(ValueError):
        clock.disconnected(primary, np.array(extra) * clock.MINUTE)


def test_real_four_hour_grid_has_208_new_paths_outside_main():
    import calendar
    from datetime import UTC, datetime

    main = []
    supplement = []
    for i in range(14):
        year, month = 2025 + (9 + i) // 12, 1 + (9 + i) % 12
        origin = int(datetime(year, month, 1, tzinfo=UTC).timestamp() * 1000)
        slots = (
            origin
            + np.arange(4560, calendar.monthrange(year, month)[1] * 1440 - 720, 240)
            * clock.MINUTE
        )
        if main:
            start = origin - clock.PREFIX * clock.MINUTE
            times = clock.boundaries(start, main[-1][-1], slots[0])
            supplement.append(start + times * clock.MINUTE)
        main.append(slots)
    primary, additional = np.concatenate(main), np.concatenate(supplement)
    assert len(primary) == 2248 and len(additional) == 208
    clock.disconnected(primary, additional)
