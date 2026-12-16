import ssl

import numpy as np
import pytest

from scripts import spot_regime_archives as archive
from scripts import spot_regime_data as data
from scripts import spot_regime_eval as ev
from scripts import spot_regime_train as train


def test_transport_only_retries_preserve_fail_closed_behavior():
    waits = []

    def transient():
        if len(waits) < 2:
            raise TimeoutError()
        return 7

    assert archive.retry_fetch(transient, waits.append, 3) == 7
    assert waits == [30, 60]
    for failure in [ValueError("checksum"), ssl.SSLCertVerificationError(), PermissionError()]:

        def invalid(exc=failure):
            raise exc

        with pytest.raises(type(failure)):
            archive.retry_fetch(invalid, waits.append, 3)
    assert waits == [30, 60]


def test_timestamp_defects_are_holes_not_shifted_or_imputed_prices():
    bars = np.full((6, 12), 100.0)
    bars[:, 0] = np.arange(6) * 60000
    bars[:, 6] = bars[:, 0] + 59999
    bars[1, 6] = bars[1, 0] - 1000
    bars[3, [0, 6]] += 10
    bars[4, 6] -= 1000
    out = data.timeline(bars, 7, 0, 60000)
    np.testing.assert_array_equal(np.isnan(out), [False, True, False, True, True, False, True])
    bars[5, 0] = bars[4, 0]
    with pytest.raises(ValueError):
        data.timeline(bars, 7, 0, 60000)


def test_gap_excludes_input_entry_and_exit_endpoints():
    good = np.ones(4000, dtype=bool)
    good[1600] = False
    ticks = np.array([1358, 1359, 1599, 1600, 2515, 2516])
    np.testing.assert_array_equal(data.eligible(good, ticks), [True, False, False, False, False, True])


def test_causal_hour_and_minute_holes_use_same_mask_across_arms():
    panel = np.full((2700, 8), 100.0)
    hours = {"valid": np.ones(60, dtype=bool)}
    idx, _, slots, stats = data.schedule(panel, 0, 0, hours, False)
    assert stats["available"] == stats["grid"]
    hours["valid"][slots[0]] = False
    panel[2400, 7] = np.nan
    filtered, _, _, stats = data.schedule(panel, 0, 0, hours, False)
    assert not set(filtered) & {idx[0], idx[-1]}
    assert stats["history_excluded"] == 1 and stats["minute_excluded"] > 0


def test_price_feature_parity_and_future_independence():
    bars = np.exp(np.random.default_rng(92).normal(0, 0.0007, (2500, 8)).cumsum(0)) * 100
    t = np.array([959, 1199, 1439])
    x, scale = data.past_features(bars, t)
    data.verify_past(bars, t, x, scale, True)
    bars[1440:] *= 9
    x2, s2 = data.past_features(bars, t)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(scale, s2)


def test_regime_net_uses_same_price_gate_and_excludes_unsafe_risk():
    v = {
        "old_flag": np.array([True, False, True]),
        "old_pred": np.array([135.0, 125.0, 115.0]),
        "old_sd": np.ones(3),
        "old_net": np.full(3, 60.0),
        "old_up": np.full(3, 0.7),
        "old_loss": np.full(3, 0.1),
        "net_net": np.ones(3),
        "net_net_sd": np.zeros(3),
        "net_up": np.full(3, 0.7),
    }
    s = {
        "pred": np.array([140.0, 130.0, 125.0]),
        "sd": np.ones(3),
        "up": np.full(3, 0.7),
        "loss": np.full(3, 0.1),
    }
    ev.attach(v, s, "raw")
    ev.attach(v, {**s, "pred": np.array([100.0, 120.0, 10.0])}, "regime")
    np.testing.assert_array_equal(v["raw_flag"], [True, False, True])
    np.testing.assert_array_equal(v["regime_flag"], [True, False, False])
    np.testing.assert_array_equal(v["raw_sd"], v["regime_sd"])
    assert v["regime_floor_net"][0] >= v["regime_cost_estimate"][0]


def test_macro_alignment_is_per_timestamp_and_nan_rejected():
    aux = np.repeat(np.arange(2)[:, None], 55, axis=1).astype(float)
    got = train.pack(np.zeros((16, 64)), np.full(16, 50.0), aux)
    assert got.shape == (16, 120) and np.all(got[:8, -55:] == 0) and np.all(got[8:, -55:] == 1)
    aux[0, 0] = np.nan
    with pytest.raises(ValueError):
        train.pack(np.zeros((16, 64)), np.full(16, 50.0), aux)
