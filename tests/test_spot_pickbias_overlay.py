import numpy as np
import pytest

from scripts.spot_pickbias_calibration import metrics
from scripts.spot_pickbias_overlay import debit, paired


def calibration_inputs(hours, picks):
    clock = np.asarray(hours, dtype=np.int64) * 3_600_000
    signals = np.zeros((len(clock), 8), dtype=bool)
    predictions = np.zeros(signals.shape)
    truth = np.zeros_like(predictions)
    for row, error in picks:
        signals[row, 0] = True
        predictions[row, 0] = error
    return clock, signals, predictions, truth


def test_at_twelve_hours_the_picked_outcome_is_still_unavailable():
    values = calibration_inputs([0, 12, 16], [(0, 150)])
    debits, counts = debit(*values)

    np.testing.assert_array_equal(counts, [0, 0, 1])
    np.testing.assert_allclose(debits, [0, 0, 10])


def test_later_truth_cannot_change_debits_before_that_pick_matures():
    clock, signals, predictions, truth = calibration_inputs(
        range(0, 36, 4), [(0, 150), (4, 100)]
    )
    original, original_counts = debit(clock, signals, predictions, truth)
    revised_truth = truth.copy()
    revised_truth[4, 0] = 110
    revised, revised_counts = debit(clock, signals, predictions, revised_truth)

    np.testing.assert_array_equal(revised_counts, original_counts)
    np.testing.assert_array_equal(revised[:-1], original[:-1])
    assert revised_counts[-1] == 2
    assert original[-1] == pytest.approx(250 / 16)
    assert revised[-1] == pytest.approx(140 / 16)


def test_observation_expires_after_twenty_eight_days():
    values = calibration_inputs([0, 16, 668, 672, 676], [(0, 150)])
    debits, counts = debit(*values)

    np.testing.assert_array_equal(counts, [0, 1, 1, 1, 0])
    np.testing.assert_allclose(debits, [0, 10, 10, 10, 0])


def test_residuals_are_clipped_individually_in_both_directions():
    values = calibration_inputs(
        [0, 12, 24, 40], [(0, 10_000), (1, 10_000), (2, -10_000)]
    )
    debits, counts = debit(*values)

    assert counts[-1] == 3
    assert debits[-1] == pytest.approx((300 + 300 - 300) / (3 + 14))


def test_large_persistent_overestimation_cannot_exceed_debit_cap():
    values = calibration_inputs(
        [*range(0, 96, 12), 100], [(row, 10_000) for row in range(8)]
    )
    debits, counts = debit(*values)

    assert counts[-1] == 8
    assert debits[-1] == 100


def test_underestimation_does_not_increase_forecast():
    values = calibration_inputs([0, 16], [(0, -150)])
    debits, counts = debit(*values)

    assert counts[-1] == 1
    assert debits[-1] == 0


@pytest.mark.parametrize("benchmark_column", [2, 4], ids=["benchmark-2", "benchmark-4"])
def test_benchmark_columns_cannot_be_picks_or_common_safe(benchmark_column):
    clock, signals, predictions, truth = calibration_inputs([0], [])
    signals[0, benchmark_column] = True

    with pytest.raises(ValueError, match="invalid picks"):
        debit(clock, signals, predictions, truth)

    view = {"safe": signals, "flags": signals, "pred": predictions}
    with pytest.raises(ValueError, match="benchmark assets traded"):
        paired(truth, {"factor": view, "conditional": view}, np.array([True]))


def test_same_coin_and_clock_are_paired_separately_from_own_entries():
    truth = np.zeros((3, 8))
    truth[0, 0] = 100
    truth[2, 0] = 999
    old_flags = np.zeros(truth.shape, dtype=bool)
    new_flags = np.zeros_like(old_flags)
    old_flags[[0, 2], 0] = True
    new_flags[1, 1] = True
    common_safe = old_flags | new_flags
    factor_safe = common_safe.copy()
    factor_safe[0, 1] = True
    factor = np.zeros_like(truth)
    factor[0, 0], factor[1, 1], factor[0, 1] = 90, 16, 600
    conditional = np.zeros_like(truth)
    conditional[0, 0], conditional[1, 1] = 80, 10
    views = {
        "factor": {"safe": factor_safe, "flags": old_flags, "pred": factor},
        "conditional": {"safe": common_safe, "flags": new_flags, "pred": conditional},
        "overlay": {
            "safe": common_safe,
            "flags": np.zeros_like(old_flags),
            "pred": conditional,
        },
    }

    result = paired(truth, views, np.array([True, True, False]))

    assert result["common_safe"]["factor"] == {
        "count": 2,
        "expected_bp": 53,
        "observed_bp": 50,
        "signed_bp": 3,
        "absolute_bp": 13,
        "overshoot_bp": 8,
    }
    assert result["old_entries"]["conditional"]["signed_bp"] == -20
    assert result["new_entries"]["factor"]["signed_bp"] == 16
    assert result["own_entries"]["conditional"]["signed_bp"] == 10
    assert result["own_entries"]["overlay"] == {
        "count": 0,
        "expected_bp": None,
        "observed_bp": None,
        "signed_bp": None,
        "absolute_bp": None,
        "overshoot_bp": None,
    }
    assert result["old_entries"]["overlay"]["count"] == 1


def test_infinite_values_are_rejected_instead_of_being_clipped_or_ignored():
    clock, signals, predictions, truth = calibration_inputs([0, 16], [(0, np.inf)])

    with pytest.raises(ValueError, match="missing matured observation"):
        debit(clock, signals, predictions, truth)
    with pytest.raises(ValueError, match="nonfinite return"):
        metrics(predictions, truth, ~signals)
