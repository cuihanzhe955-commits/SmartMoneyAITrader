from copy import deepcopy

import pytest

from scripts.spot_stress_readout import device_counts, paired_weeks


def test_stress_reselects_the_best_week_but_also_checks_the_regular_best_week():
    base = {"2026-W02": 10.0, "2026-W03": -5.0, "2026-W01": 40.0}
    stress = {"2026-W01": -5.0, "2026-W03": 4.0, "2026-W02": 16.0}
    original = deepcopy((base, stress))

    actual = paired_weeks(base, stress)

    assert actual == {
        "regular_week": "2026-W01",
        "stress_week": "2026-W02",
        "base_ex": 5.0,
        "same_week_ex": 20.0,
        "stress_ex": -1.0,
        "robust": False,
    }
    assert (base, stress) == original


def test_ties_pick_earliest_week_and_positive_results_can_pass():
    base = {"2026-W04": 6.0, "2026-W02": 6.0, "2026-W03": -1.0}
    stress = {"2026-W03": 4.0, "2026-W04": -1.0, "2026-W02": 4.0}

    actual = paired_weeks(base, stress)

    assert actual == {
        "regular_week": "2026-W02",
        "stress_week": "2026-W02",
        "base_ex": 5.0,
        "same_week_ex": 3.0,
        "stress_ex": 3.0,
        "robust": True,
    }


def test_a_zero_leave_one_week_out_return_does_not_pass():
    base = {"2026-W01": 7.0, "2026-W02": 2.0, "2026-W03": -2.0}
    stress = {"2026-W01": 5.0, "2026-W02": 3.0, "2026-W03": -2.0}

    actual = paired_weeks(base, stress)

    assert actual["base_ex"] == 0.0
    assert actual["same_week_ex"] == actual["stress_ex"] == 1.0
    assert actual["robust"] is False


@pytest.mark.parametrize("week", [None, "2026-W01"])
def test_insufficient_week_history_has_no_exclusion_estimates(week):
    base = {} if week is None else {week: 5.0}
    stress = {} if week is None else {week: 3.0}
    actual = paired_weeks(base, stress)

    assert actual == {
        "regular_week": week,
        "stress_week": week,
        "base_ex": None,
        "same_week_ex": None,
        "stress_ex": None,
        "robust": False,
    }


@pytest.mark.parametrize(
    "stress",
    [
        {"2026-W02": 1.0},
        {"2026-W01": True},
        {"2026-W01": "1.0"},
        {"2026-W01": float("inf")},
        {"2026-W01": float("nan")},
    ],
)
def test_unmatched_weeks_and_invalid_return_values_are_rejected(stress):
    with pytest.raises(ValueError):
        paired_weeks({"2026-W01": 1.0}, stress)


def _member(seed, devices, *, cpu, cuda):
    return {"seed": seed, "devices": devices, "steps": {"cpu": cpu, "cuda": cuda}}


def test_cuda_step_count_respects_the_short_block_at_each_epoch_boundary():
    members = [
        _member(1, ["cuda", "cuda", "cpu", "cpu", "cpu", "cuda"], cpu=10, cuda=10),
        _member(2, ["cpu"] * 6, cpu=20, cuda=0),
    ]
    original = deepcopy(members)

    assert device_counts(members, epochs=2, stride=4) == {"cpu": 30, "cuda": 10}
    assert members == original


@pytest.mark.parametrize(
    ("members", "epochs", "stride"),
    [
        ([], 1, 1),
        ([_member(1, ["cpu"], cpu=1, cuda=0)], 0, 1),
        ([_member(1, ["cpu"], cpu=1, cuda=0)], 1, 0),
        ([_member(1, ["mps"], cpu=0, cuda=1)], 1, 4),
        ([_member(1, ["cpu", "cpu"], cpu=7, cuda=0)], 2, 4),
        ([_member(1, ["cpu"], cpu=True, cuda=0)], 1, 4),
        ([_member(1, ["cpu"], cpu=4, cuda=-1)], 1, 4),
        ([_member(1, ["cpu"], cpu=7, cuda=0)], 1, 4),
        ([_member(1, ["cuda", "cpu"], cpu=4, cuda=3)], 1, 4),
        ([_member(1, ["cpu"], cpu=4, cuda=0)] * 2, 1, 4),
    ],
)
def test_invalid_device_receipts_are_rejected(members, epochs, stride):
    with pytest.raises(ValueError):
        device_counts(members, epochs=epochs, stride=stride)
