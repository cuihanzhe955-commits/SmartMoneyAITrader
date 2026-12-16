import numpy as np
import pytest

from scripts.spot_calibrated_model import calibrate, choose_epoch, decode, select


@pytest.mark.parametrize(
    ("point", "truth", "slope", "intercept"),
    [
        ([0.0, 20.0], [5.0, 25.0], 0.5, 10.0),
        ([0.0, 20.0], [100.0, 0.0], 0.0, 15.0),
        ([0.0, 20.0], [-100.0, -40.0], 1.0, -15.0),
        ([5.0, 5.0], [1.0, 3.0], 0.0, 2.0),
    ],
)
def test_calibration_population_moments_and_clipping(point, truth, slope, intercept):
    result = calibrate(np.array(point), np.array(truth))
    assert result["slope"] == pytest.approx(slope)
    assert result["intercept"] == pytest.approx(intercept)


@pytest.mark.parametrize(
    ("point", "truth"),
    [
        ([1.0], [1.0]),
        ([1.0, 2.0], [1.0]),
        ([[1.0, 2.0]], [[1.0, 2.0]]),
        ([1.0, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.inf]),
    ],
)
def test_calibration_rejects_invalid_vectors(point, truth):
    with pytest.raises(ValueError):
        calibrate(np.array(point), np.array(truth))


def test_epoch_uses_first_minimum_and_one_based_index():
    assert choose_epoch([0.5]) == 1
    assert choose_epoch([3.0, 2.0, 2.0, 4.0]) == 2
    assert choose_epoch([1.0] * 9 + [0.0]) == 10


@pytest.mark.parametrize("scores", [[], [0.0] * 11, [np.nan], [np.inf], [[0.0]]])
def test_epoch_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        choose_epoch(scores)


def test_selection_ranks_net_margin_by_group_and_breaks_ties_by_slot():
    pred = np.array(
        [70.0, 70.0, 800.0, 80.0, 900.0, 60.0, 0.0, 0.0, 55.0, 58.0, 700.0, 0.0, 900.0, 70.0, 0.0, 0.0]
    )
    risk = np.zeros_like(pred)
    risk[3] = 1.0
    eligible = np.ones(pred.shape, dtype=bool)
    eligible[[2, 4, 10, 12, 13]] = False
    result = select(pred, risk, eligible)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, np.isin(np.arange(16), [0, 9]))


def test_selection_does_not_trade_context_slots_with_an_unsafe_mask():
    pred = np.zeros(8)
    pred[[2, 4]] = [100.0, 120.0]
    try:
        result = select(pred, np.zeros(8), np.ones(8, dtype=bool))
    except ValueError:
        return
    np.testing.assert_array_equal(result, np.zeros(8, dtype=bool))


def test_selection_requires_strictly_positive_margin_at_exact_cost():
    gross = 55.0
    entry = (1 + 0.0015) * (1 + 0.001)
    exit_ = (1 - 0.0015) * (1 - 0.001)
    zero_margin_risk = (gross * exit_ + 10_000 * (exit_ - entry)) / entry / 12.5
    pred = np.zeros((3, 8))
    pred[:, 0] = [50.1, gross, gross]
    risk = np.zeros_like(pred)
    risk[:, 0] = [0.0, zero_margin_risk, zero_margin_risk - 1e-8]
    eligible = np.zeros_like(pred, dtype=bool)
    eligible[:, 0] = True
    result = select(pred.ravel(), risk.ravel(), eligible.ravel())
    np.testing.assert_array_equal(result, np.arange(24) == 16)


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "partial",
        "unaligned",
        "shape",
        "pred_nan",
        "risk_nan",
        "risk_negative",
        "risk_large",
        "mask_integer",
    ],
)
def test_selection_rejects_invalid_vectors(case):
    pred, risk, eligible = np.zeros(8), np.zeros(8), np.zeros(8, dtype=bool)
    invalid = {
        "empty": (pred[:0], risk[:0], eligible[:0]),
        "partial": (pred[:7], risk[:7], eligible[:7]),
        "unaligned": (pred, risk[:7], eligible),
        "shape": (pred[None], risk, eligible),
        "pred_nan": (pred + np.nan, risk, eligible),
        "risk_nan": (pred, risk + np.nan, eligible),
        "risk_negative": (pred, risk - 0.01, eligible),
        "risk_large": (pred, risk + 1.01, eligible),
        "mask_integer": (pred, risk, eligible.astype(int)),
    }
    with pytest.raises(ValueError):
        select(*invalid[case])


def test_decode_averages_member_expectations_and_uses_population_sd():
    member_a = np.array([[2.0, -1.0, 0.0, 3.0, -2.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    member_b = np.array([[-2.0, 0.0, 1.0, -2.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    logits = np.stack([member_a, member_b])
    probabilities = 1 / (1 + np.exp(-logits[:, :, :3]))
    gain, loss = np.moveaxis(np.logaddexp(0, logits[:, :, 3:]), -1, 0)
    up = probabilities[:, :, 0]
    expectations = 150 * (up * gain - (1 - up) * loss)
    result = decode([member_a, member_b])
    np.testing.assert_allclose(result["pred"], expectations.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(result["sd"], expectations.std(axis=0), atol=1e-12)
    for name, expected in zip(("up", "win", "loss"), probabilities.mean(axis=0).T):
        np.testing.assert_allclose(result[name], expected)


@pytest.mark.parametrize(
    "members",
    [[], [np.zeros(5)], [np.zeros((2, 4))], [np.zeros((1, 5)), np.zeros((2, 5))], [np.full((1, 5), np.inf)]],
)
def test_decode_rejects_invalid_ensemble(members):
    with pytest.raises(ValueError):
        decode(members)
