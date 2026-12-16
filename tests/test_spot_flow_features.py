import numpy as np
import pytest

from scripts.spot_flow_features import NAMES, features, past_funding

HOUR = 3_600_000
DECISION = 100 * HOUR


def history(minutes=1500):
    bars = np.full((minutes, 8), 100.0)
    tape = np.broadcast_to([100.0, 50.0, 20.0], (minutes, 8, 3)).copy()
    rates = (
        np.array([[DECISION - HOUR, 0.001], [DECISION - HOUR + 1, 0.8]]),
        np.array([[DECISION - 10 * HOUR, -0.002]]),
    )
    return bars, tape, rates


def test_flow_shape_and_exact_past_windows():
    bars, tape, rates = history()
    t = 1440
    tape[t, 0] = 200, 160, 40
    tape[t - 74 : t - 14, 1, 1] = 0
    tape[:, 2] = 0
    bars[t, 0] = 90
    bars[t, 1] = 110
    out = features(bars, tape, [t], [DECISION], rates)
    assert out.shape == (1, 8, len(NAMES))
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    for window in (15, 60, 240):
        assert out[0, 0, NAMES.index(f"imbalance_{window}m")] == pytest.approx(
            120 / (100 * window + 100)
        )
        assert out[0, 0, NAMES.index(f"relative_volume_{window}m")] == pytest.approx(
            1 / window
        )
        assert out[
            0, 0, NAMES.index(f"relative_trade_intensity_{window}m")
        ] == pytest.approx(1 / window)
    assert out[0, 0, NAMES.index("drawdown_480m")] == pytest.approx(-0.1)
    assert out[0, 0, NAMES.index("move_60m_vs_480m")] == pytest.approx(
        np.log(0.9) * (1 - 60 / 480)
    )
    assert out[0, 1, NAMES.index("reversal_with_selling")] == pytest.approx(np.log(1.1))
    np.testing.assert_array_equal(out[0, 2, :13], 0)
    np.testing.assert_allclose(out[0, :, -2:], np.tile([0.001, -0.002], (8, 1)))


def test_future_rows_and_unrequested_nan_do_not_change_features():
    bars, tape, rates = history()
    t = 1441
    expected = features(bars, tape, [t], [DECISION], rates)
    bars[t + 1 :] = np.nan
    tape[t + 1 :] *= 1000
    bars[0] = np.nan
    tape[0] = np.nan
    np.testing.assert_array_equal(
        features(bars, tape, [t], [DECISION], rates), expected
    )
    tape[t - 1440, 0, 0] = np.nan
    with pytest.raises(ValueError, match="requested decision window"):
        features(bars, tape, [t], [DECISION], rates)
    with pytest.raises(ValueError, match="1,440 preceding minutes"):
        features(bars, tape, [1439], [DECISION], rates)


def test_funding_lag_includes_exact_boundary_and_rejects_missing_or_stale():
    _, _, rates = history()
    np.testing.assert_allclose(past_funding([DECISION], rates), [[0.001, -0.002]])
    with pytest.raises(ValueError, match="one-hour cutoff"):
        past_funding([DECISION - 1], rates)
    with pytest.raises(ValueError, match="ten hours old"):
        past_funding([DECISION + 1], rates)


def test_empty_and_unsorted_decisions_preserve_shape_and_order():
    bars, tape, rates = history()
    bars[1442] = 101
    empty = features(bars, tape, np.array([], dtype=np.int64), [], rates)
    assert empty.shape == (0, 8, len(NAMES))
    ordered = features(bars, tape, [1440, 1442], [DECISION, DECISION], rates)
    reversed_rows = features(bars, tape, [1442, 1440], [DECISION, DECISION], rates)
    np.testing.assert_array_equal(reversed_rows, ordered[::-1])
