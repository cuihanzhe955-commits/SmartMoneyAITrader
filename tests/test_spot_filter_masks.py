import numpy as np
import pytest

from scripts.spot_filter_eval import masks
from scripts.spot_filter_train import split


def test_split_fits_all_may_decisions():
    minutes = np.array([0, 15 * 1440, 31 * 1440 - 1])

    fit, calibration = split(minutes, "2024-05")

    np.testing.assert_array_equal(fit, [True, True, True])
    np.testing.assert_array_equal(calibration, [False, False, False])


def test_split_embargoes_june_decisions_whose_horizon_reaches_calibration():
    first_calibration = 15 * 1440
    minutes = np.array(
        [
            0,
            first_calibration - 242,
            first_calibration - 241,
            first_calibration - 1,
            first_calibration,
            30 * 1440 - 1,
        ]
    )

    fit, calibration = split(minutes, "2024-06")

    np.testing.assert_array_equal(fit, [True, True, False, False, False, False])
    np.testing.assert_array_equal(calibration, [False, False, False, False, True, True])


def test_split_rejects_unrecognized_month():
    with pytest.raises(ValueError):
        split(np.array([0]), "2024-07")


@pytest.fixture
def entries():
    return {
        "old_flag": np.array([True, True, True, True, False, True]),
        "net_net": np.array([2.0, 2.0, 1.0, 2.0, 2.0, 0.0]),
        "net_net_sd": np.ones(6),
        "net_up": np.array([0.6, 0.6, 0.6, 0.5, 0.6, 0.9]),
    }


def test_masks_partition_entries_and_use_strict_agreement(entries):
    score = np.array([0.6, 0.4, 0.5, 0.5, 0.9, 0.7])

    result = masks(entries, score, 0.5)

    assert set(result) == {"filter", "rejected", "agree"}
    for value in result.values():
        assert value.dtype == np.dtype(bool)
    np.testing.assert_array_equal(result["filter"], [True, False, True, True, False, True])
    np.testing.assert_array_equal(result["rejected"], [False, True, False, False, False, False])
    np.testing.assert_array_equal(result["agree"], [True, True, False, False, False, False])
    assert not np.any(result["filter"] & result["rejected"])
    np.testing.assert_array_equal(result["filter"] | result["rejected"], entries["old_flag"])


def test_masks_do_not_force_an_entry_when_all_scores_are_below_cut(entries):
    result = masks(entries, np.full(6, 0.4), 0.5)

    assert not np.any(result["filter"])
    np.testing.assert_array_equal(result["rejected"], entries["old_flag"])


def test_masks_retain_every_qualifying_signal_without_allocation():
    size = 64
    entries = {
        "old_flag": np.ones(size, dtype=bool),
        "net_net": np.full(size, 2.0),
        "net_net_sd": np.ones(size),
        "net_up": np.full(size, 0.6),
    }

    result = masks(entries, np.full(size, 0.5), 0.5)

    assert np.all(result["filter"])
    assert np.all(result["agree"])
    assert not np.any(result["rejected"])


@pytest.mark.parametrize(
    ("score", "cut"),
    [
        (np.array([0.6, 0.4, 0.5, 0.5, np.nan, 0.7]), 0.5),
        (np.full(6, 0.5), np.nan),
        (np.full(5, 0.5), 0.5),
    ],
    ids=["nan-score", "nan-cut", "wrong-length"],
)
def test_masks_reject_invalid_scores(entries, score, cut):
    with pytest.raises(ValueError):
        masks(entries, score, cut)
