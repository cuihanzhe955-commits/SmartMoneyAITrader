import math
from itertools import combinations

import numpy as np
import pytest

from scripts import spot_peer_model as model

TRADABLE = (0, 1, 3, 5, 6, 7)
CONTEXT = (2, 4)


def _basket(tradable, context=(0, 0)):
    basket = np.zeros(8, dtype=np.float64)
    basket[list(TRADABLE)] = tradable
    basket[list(CONTEXT)] = context
    return basket


def _assessment_rows(gross):
    return None, None, gross


def test_labels_center_each_eight_slot_timestamp_and_exclude_context():
    first = _basket([0, 250, 500, 750, 1000, 1250], (50000, -50000))
    second = _basket([1500, 1250, 1000, 750, 500, 250], (-70000, 70000))
    gross = np.concatenate((first, second))
    before = gross.copy()
    expected = np.concatenate(
        (
            _basket([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]),
            _basket([2.5, 1.5, 0.5, -0.5, -1.5, -2.5]),
        )
    ).reshape(-1, 1)

    labels = model.labels(gross)
    translated = gross.reshape(-1, 8) + np.array([[2000], [-1750]])
    translated[:, CONTEXT] = 999999

    assert labels.shape == (16, 1)
    assert labels.dtype == np.float32
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(model.labels(translated.ravel()), expected)
    np.testing.assert_array_equal(gross, before)


@pytest.mark.parametrize(
    "gross",
    [
        np.empty(0),
        np.zeros(7),
        np.zeros((1, 8)),
        _basket([0] * 6, (np.nan, 0)),
        _basket([0, 0, np.inf, 0, 0, 0]),
    ],
    ids=["empty", "partial-basket", "matrix", "nan-context", "infinite-target"],
)
def test_labels_reject_invalid_targets(gross):
    with pytest.raises(ValueError):
        model.labels(gross)


def test_assess_ranking_direction_and_tie_credit():
    gross = _basket([0, 0, 250, 500, 750, 1000], (10000, -10000))
    prediction = _basket([-3, -2, -1, 1, 2, 3], (-10000, 10000))
    rows = _assessment_rows(gross)

    correct = model.assess(prediction, rows)
    reversed_direction = model.assess(-prediction, rows)
    tied_prediction = model.assess(np.zeros(8), rows)
    two_rank_predictions_tied = prediction.copy()
    two_rank_predictions_tied[3] = two_rank_predictions_tied[5]
    partial_tie = model.assess(two_rank_predictions_tied, rows)

    assert correct["pair_accuracy"] == pytest.approx(14.5 / 15)
    assert reversed_direction["pair_accuracy"] == pytest.approx(0.5 / 15)
    assert tied_prediction["pair_accuracy"] == pytest.approx(0.5)
    assert partial_tie["pair_accuracy"] == pytest.approx(14 / 15)


def test_assess_score_matches_independent_pair_and_smooth_l1_reference():
    gross = np.vstack(
        (
            _basket([0, 250, 500, 750, 1000, 1250], (8100, 9000)),
            _basket([1250, 1000, 750, 500, 250, 0], (-9200, -8700)),
        )
    )
    rank = np.vstack(
        (
            _basket([-2.5, -0.875, -0.75, -0.25, 2.5, 3], (-3100, 2200)),
            _basket([1, 2, -0.25, 0.25, -2.25, -2], (2400, -5200)),
        )
    )
    gross_before = gross.copy()
    rank_before = rank.copy()
    pair_costs = []
    errors = []
    for gross_row, rank_row in zip(gross, rank):
        raw_targets = [float(gross_row[asset]) for asset in TRADABLE]
        basket_mean = math.fsum(raw_targets) / len(raw_targets)
        targets = [(value - basket_mean) / 250 for value in raw_targets]
        predictions = [float(rank_row[asset]) for asset in TRADABLE]
        errors.extend(abs(pred - target) for pred, target in zip(predictions, targets))
        for left, right in combinations(range(len(TRADABLE)), 2):
            gap = predictions[left] - predictions[right]
            lower_cost = math.log1p(math.exp(gap))
            higher_cost = math.log1p(math.exp(-gap))
            if targets[left] > targets[right]:
                pair_costs.append(higher_cost)
            elif targets[left] < targets[right]:
                pair_costs.append(lower_cost)
            else:
                pair_costs.append((lower_cost + higher_cost) / 2)

    beta = 0.75
    smooth_l1_costs = [
        min(error, beta) ** 2 / (2 * beta) + max(error - beta, 0) for error in errors
    ]
    expected_score = math.fsum(pair_costs) / len(pair_costs) + 0.5 * math.fsum(
        smooth_l1_costs
    ) / len(smooth_l1_costs)

    metrics = model.assess(rank.ravel(), _assessment_rows(gross.ravel()))

    assert metrics["score"] == pytest.approx(expected_score)
    assert metrics["mae_relative_bp"] == pytest.approx(
        250 * math.fsum(errors) / len(errors)
    )
    assert metrics["timestamps"] == 2
    np.testing.assert_array_equal(gross, gross_before)
    np.testing.assert_array_equal(rank, rank_before)


def test_assess_rejects_different_prediction_and_target_cohorts():
    with pytest.raises(ValueError):
        model.assess(np.zeros(16), _assessment_rows(np.zeros(8)))


def test_decode_averages_members_without_changing_timestamp_order_or_inputs():
    first = np.concatenate(
        (
            _basket([-3, -2, -1, 1, 2, 3], (93, -45)),
            _basket([3, 2, 1, -1, -2, -3], (42, -83)),
        )
    )
    second = np.concatenate(
        (
            _basket([1, 0, -1, -2, 0, 2], (-9, 3)),
            _basket([0, 0, 0, 0, 0, 0], (-30, 33)),
        )
    )
    outputs = np.stack((first, second))[:, :, None]
    before = outputs.copy()
    expected = np.concatenate(
        (
            _basket([-1, -1, -1, -0.5, 1, 2.5], (42, -21)),
            _basket([1.5, 1, 0.5, -0.5, -1, -1.5], (6, -25)),
        )
    )

    result = model.decode(outputs)

    assert result.shape == (16,)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(outputs, before)


@pytest.mark.parametrize(
    "outputs",
    [
        np.zeros((0, 8, 1)),
        np.zeros((1, 0, 1)),
        np.zeros((1, 7, 1)),
        np.zeros((1, 8, 2)),
        np.zeros((1, 8)),
        np.full((1, 8, 1), np.nan),
        _basket([0] * 6, (np.inf, 0)).reshape(1, 8, 1),
        np.ones((1, 8, 1)),
    ],
    ids=[
        "no-members",
        "no-timestamps",
        "partial-basket",
        "wrong-output-width",
        "missing-output-axis",
        "nan",
        "infinite-context",
        "uncentered",
    ],
)
def test_decode_rejects_invalid_ensembles(outputs):
    with pytest.raises(ValueError):
        model.decode(outputs)
