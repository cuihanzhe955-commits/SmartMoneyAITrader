import numpy as np
import pytest

from scripts.spot_patch_features import label, patches


def minute_data():
    minute = np.arange(1700)[:, None]
    asset = np.arange(8)[None, :]
    bars = np.exp(minute * (asset + 1) * 0.00001)
    bars[60:, 3] *= np.exp(0.004)
    bars[1440:, 5] *= np.exp(0.006)
    quote = (1 + minute % 83) * (asset + 1)
    quote[:, 0] = 0
    tape = np.stack((quote, quote * (asset / 8), np.broadcast_to(asset + 1, quote.shape)), axis=2)
    return bars, tape


def expected_hour(bars, tape, start):
    stop = start + 60
    gross = 10_000 * np.log(bars[stop] / bars[start])
    minute_log = np.diff(np.log(bars[start : stop + 1]), axis=0)
    volatility = 10_000 * np.sqrt(np.sum(minute_log**2, axis=0))
    market = np.full(8, (gross[2] + gross[4]) / 2)
    quote, taker, _ = tape[start + 1 : stop + 1].sum(axis=0).T
    imbalance = np.divide(2 * taker - quote, quote, out=np.zeros_like(quote), where=quote != 0)
    return np.column_stack((gross, volatility, market, gross - market, np.log1p(quote), imbalance))


def test_patch_features_follow_hour_boundaries_and_symbol_order():
    bars, tape = minute_data()
    result = patches(bars, tape, np.array([1440, 1500]))

    assert result.shape == (16, 24, 6)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    for block, first in enumerate((0, 60)):
        selected = result[8 * block : 8 * (block + 1)]
        expected = np.stack([expected_hour(bars, tape, first + 60 * hour) for hour in range(24)], axis=1)
        np.testing.assert_allclose(selected, expected, rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(selected[0, :, 4:], np.zeros((24, 2)))


def test_patches_match_exact_closed_prefix_and_ignore_future_changes():
    bars, tape = minute_data()
    idx = np.array([1440])
    prefix = patches(bars[:1441], tape[:1441], idx)
    np.testing.assert_array_equal(patches(bars, tape, idx), prefix)

    bars[1441:] *= 100
    tape[1441:, :, :2] *= 20
    tape[1441:, :, 2] += 1000
    np.testing.assert_array_equal(patches(bars, tape, idx), prefix)


@pytest.mark.parametrize("defect", ["negative-close", "nonfinite-volume", "excess-taker-volume"])
def test_patches_reject_invalid_values_in_used_window(defect):
    bars, tape = minute_data()
    if defect == "negative-close":
        bars[100, 3] = -1
    elif defect == "nonfinite-volume":
        tape[100, 3, 0] = np.nan
    else:
        tape[100, 3, 1] = tape[100, 3, 0] + 1
    with pytest.raises(ValueError):
        patches(bars, tape, np.array([1440]))


@pytest.mark.parametrize("idx", [[1439], [1441, 1440]])
def test_patches_reject_early_or_nonmonotonic_indices(idx):
    bars, tape = minute_data()
    with pytest.raises(ValueError):
        patches(bars, tape, np.array(idx))


def test_label_uses_next_close_and_includes_both_drawdown_boundaries():
    idx = 1440
    entry = np.array([90, 100, 200, 40, 60, 150, 250, 128], dtype=float)
    bars = np.tile(entry, (idx + 243, 1))
    bars[idx] = 1.0
    bars[idx + 242] = 1.0
    bars[idx + 2, 0] = 0.995 * entry[0]
    bars[idx + 2, 1] = 0.99501 * entry[1]
    gross = np.array([100, -20, -50, 5, 10, -10, 30, 0])
    bars[idx + 241] = entry * (1 + gross / 10_000)

    actual, drawdown = label(bars, np.array([idx]))

    assert actual.shape == drawdown.shape == (8,)
    assert np.issubdtype(actual.dtype, np.floating)
    assert drawdown.dtype == np.bool_
    np.testing.assert_allclose(actual, gross, atol=1e-8)
    np.testing.assert_array_equal(drawdown, [True, False, True, False, False, False, False, False])


def test_label_rejects_missing_exit_row():
    bars = np.ones((1681, 8))
    with pytest.raises(ValueError):
        label(bars, np.array([1440]))
