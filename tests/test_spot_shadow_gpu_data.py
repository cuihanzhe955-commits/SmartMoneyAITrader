import numpy as np
import pytest

from scripts.spot_shadow_gpu_data import panel


ASSETS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def test_panel_first_prediction_and_outcome_horizons():
    bars = np.full((68, len(ASSETS)), 100.0)
    bars[61, 0] = 110.0
    bars[62, 0] = 112.0
    bars[66, 0] = 115.0
    bars[67, 0] = 117.0

    result = panel(bars, ASSETS)

    np.testing.assert_array_equal(result["minute"], [61, 61, 61])
    assert result["x"].shape == (len(ASSETS), 64)
    assert result["x"].dtype == np.float32
    assert result["target"][0] == pytest.approx((115.0 / 110.0 - 1) * 1e4)
    assert result["next_return"][0] == pytest.approx(117.0 / 112.0 - 1)


def test_panel_uses_current_own_move_and_lagged_btc_eth_moves():
    bars = np.full((68, len(ASSETS)), 100.0)
    peer_bps = np.array([2.0, -3.0, 0.0])
    own_bps = np.array([-4.0, 3.0, 5.0])
    bars[60] = 100.0 * np.exp(peer_bps / 1e4)
    bars[61] = bars[60] * np.exp(own_bps / 1e4)

    x = panel(bars, ASSETS)["x"]
    expected_own = own_bps / (np.sqrt((peer_bps**2 + own_bps**2) / 60) + 1)
    expected_peer = peer_bps / (np.abs(peer_bps) / np.sqrt(60) + 1)

    # Slice the one-minute span and use small moves so clipping does not mask the formulas.
    np.testing.assert_allclose(x[:, 0], expected_own, rtol=1e-6)
    for i, col in enumerate((3, 5)):
        np.testing.assert_allclose(x[:, col], expected_peer[i], rtol=1e-6)
        np.testing.assert_allclose(
            x[:, col + 1], expected_own - expected_peer[i], rtol=1e-6
        )


def test_panel_prediction_inputs_ignore_quotes_after_prediction():
    bars = 100.0 * np.exp(np.arange(80)[:, None] * np.array([0.0004, -0.0003, 0.0002]))
    changed = bars.copy()
    changed[63:] *= [0.97, 1.05, 1.02]

    baseline = panel(bars, ASSETS)
    modified = panel(changed, ASSETS)
    prior_rows = baseline["minute"] <= 62

    for name in ("x", "scale", "reversal", "minute"):
        np.testing.assert_array_equal(baseline[name][prior_rows], modified[name][prior_rows])
    assert np.any(baseline["target"][prior_rows] != modified["target"][prior_rows])


@pytest.mark.parametrize("offset", range(1, 7))
def test_panel_drop_threshold_is_inclusive_and_uses_quotes_through_t_plus_five(offset):
    bars = np.full((68, len(ASSETS)), 100.0)
    bars[61 + offset, 0] = 99.5
    bars[61 + offset, 1] = 99.5001

    np.testing.assert_array_equal(panel(bars, ASSETS)["drop"], [offset <= 5, False, False])


def test_panel_drops_trailing_partial_window():
    bars = np.full((69, len(ASSETS)), 100.0)
    complete = panel(bars, ASSETS)
    bars[-1, 0] = 90.0
    extended = panel(bars, ASSETS)
    truncated = panel(bars[:-1], ASSETS)

    np.testing.assert_array_equal(complete["minute"], [61, 61, 61, 62, 62, 62])
    for name in complete:
        np.testing.assert_array_equal(truncated[name], complete[name][:len(ASSETS)])
        np.testing.assert_array_equal(truncated[name], extended[name][:len(ASSETS)])
    assert extended["next_return"][len(ASSETS)] == pytest.approx(-0.10)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_panel_rejects_invalid_quotes(invalid):
    bars = np.full((68, len(ASSETS)), 100.0)
    bars[45, 0] = invalid

    with pytest.raises(ValueError, match="bad market panel"):
        panel(bars, ASSETS)


def test_panel_five_minute_stride_matches_subsampled_one_minute_rows():
    bars = 100.0 * np.exp(np.arange(80)[:, None] * np.array([0.0004, -0.0003, 0.0002]))

    dense = panel(bars, ASSETS)
    sparse = panel(bars, ASSETS, step=5)
    expected = np.isin(dense["minute"], [61, 66, 71])

    np.testing.assert_array_equal(sparse["minute"], np.repeat([61, 66, 71], len(ASSETS)))
    for name in dense:
        np.testing.assert_array_equal(sparse[name], dense[name][expected])
