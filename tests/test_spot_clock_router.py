from datetime import UTC, datetime

import numpy as np
import pytest

from scripts.spot_clock_router import route

HOUR = 3_600_000
DAY = 24 * HOUR
START = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() * 1000)


def fixture(days=9):
    timestamps = START + np.arange(days * 6, dtype=np.int64) * 4 * HOUR
    direction = np.where((np.arange(len(timestamps)) // 3) % 2, -1, 1)
    truth = direction[:, None] * np.arange(90.0, 150.0, 10.0)[None, :]
    return timestamps, -truth, truth.copy(), truth


def row(day, hour):
    return (day - 1) * 6 + hour // 4


def test_maturity_and_minimum_count():
    t, peer, tide, truth = fixture()
    choice, count, votes = route(t, peer, tide, truth)
    i, j = row(8, 4), row(8, 8)
    assert choice.dtype == np.bool_
    assert count.dtype.kind in "iu" and votes.dtype.kind in "iu"
    assert choice.shape == count.shape == votes.shape == t.shape
    # At 04:00 the preceding day's 16:00 label still has one minute left.
    assert count[i] == 13
    assert not choice[:j].any()
    assert count[j] == 14
    assert votes[j] == 3
    assert choice[j]


def test_majority_can_disagree_with_gross_mae_and_ties_keep_peer():
    t, _, _, truth = fixture()
    i = row(8, 8)
    peer = np.sign(truth) * -20.0
    tide = np.sign(truth) * 700.0
    choice, _, votes = route(t, peer, tide, truth)
    assert votes[i] == 2
    assert choice[i]
    choice, _, votes = route(t, peer, peer.copy(), truth)
    assert not votes.any()
    assert not choice.any()


def test_unmatured_outcomes_cannot_change_earlier_decisions():
    t, peer, tide, truth = fixture(38)
    k = row(8, 8)
    original = route(t, peer, tide, truth)
    modified = truth.copy()
    unavailable = t + 721 * 60_000 > t[k]
    assert unavailable[k - 3 : k + 1].all()
    modified[unavailable] *= -1
    changed = route(t, peer, tide, modified)
    for original_column, changed_column in zip(original, changed, strict=True):
        np.testing.assert_array_equal(original_column[: k + 1], changed_column[: k + 1])
    assert original[0][-1]
    assert not changed[0][-1]


def test_history_includes_28_day_boundary_then_expires():
    t, peer, tide, truth = fixture(29)
    _, count, _ = route(t, peer, tide, truth)
    i = row(29, 4)
    assert count[i] == 55
    # The Jan 1 04:00 sample expires between these two observations.
    assert count[i + 1] == 55
    t, peer, tide, truth = fixture()
    t = np.r_[t, t[-1] + 29 * DAY]
    peer = np.vstack([peer, peer[-1]])
    tide = np.vstack([tide, tide[-1]])
    truth = np.vstack([truth, truth[-1]])
    choice, count, _ = route(t, peer, tide, truth)
    assert count[-1] == 0
    assert not choice[-1]


@pytest.mark.parametrize("invalid", ["shape", "nan", "duplicate", "misaligned"])
def test_reject_invalid_inputs(invalid):
    t, peer, tide, truth = fixture()
    if invalid == "shape":
        peer = peer[:, :5]
    elif invalid == "nan":
        tide[0, 0] = np.nan
    elif invalid == "duplicate":
        t[1] = t[0]
    else:
        t[1] += 60_000
    with pytest.raises(ValueError):
        route(t, peer, tide, truth)
