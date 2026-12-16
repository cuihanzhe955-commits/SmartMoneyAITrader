import numpy as np
import pytest

from scripts import spot_shadow_horizon_data as horizon


ASSETS = ("BTCUSDT", "ETHUSDT", "XRPUSDT")


def _prices(n=1681):
    minute = np.arange(n, dtype=float)[:, None]
    frequency = np.array([41, 53, 71])
    amplitude = np.array([0.004, 0.006, 0.008])
    return 100 * np.exp(amplitude * np.sin(minute / frequency))


def _row(result, minute):
    return result["minute"] == minute


def test_train_and_evaluation_decisions_use_distinct_strides():
    values = _prices()
    train = horizon.panel(values, ASSETS, train=True)
    evaluation = horizon.panel(values, ASSETS, train=False)

    train_minutes = np.arange(915, 1440, 5)
    np.testing.assert_array_equal(
        train["minute"], np.repeat(train_minutes, len(ASSETS))
    )
    np.testing.assert_array_equal(train_minutes[:3], [915, 920, 925])
    np.testing.assert_array_equal(
        evaluation["minute"], np.repeat([959, 1199, 1439], len(ASSETS))
    )
    assert train["x"].shape == (len(train_minutes) * len(ASSETS), 64)
    assert evaluation["x"].shape == (3 * len(ASSETS), 64)


@pytest.mark.parametrize(
    ("minute", "train"), [(915, True), (920, True), (925, True), (959, False)]
)
def test_features_sample_every_15_minutes_and_lag_btc_eth(minute, train):
    values = _prices()
    result = horizon.panel(values, ASSETS, train=train)
    rows = _row(result, minute)
    features = result["x"][rows]

    sampled = values[np.arange(minute - 61 * 15, minute + 1, 15)]
    log_prices = np.log(sampled)
    moves = np.diff(log_prices, axis=0) * 10_000
    own_rms = np.sqrt(np.mean(moves[1:] ** 2, axis=0))
    peer_rms = np.sqrt(np.mean(moves[:-1] ** 2, axis=0))
    expected_scale = np.sqrt(25 + 16 * own_rms**2).clip(5, 600)
    np.testing.assert_allclose(result["scale"][rows], expected_scale)

    for group, span in enumerate((1, 2, 3, 5, 10, 15, 30, 60)):
        own_gain = (log_prices[-1] - log_prices[-1 - span]) * 10_000
        peer_gain = (log_prices[-2] - log_prices[-2 - span]) * 10_000
        own = own_gain / (np.sqrt(span) * (own_rms + 1))
        peers = peer_gain / (np.sqrt(span) * (peer_rms + 1))
        for field, expected in (
            (0, own),
            (3, peers[0]),
            (4, own - peers[0]),
            (5, peers[1]),
            (6, own - peers[1]),
        ):
            expected = np.broadcast_to(expected, (len(ASSETS),)).clip(-8, 8)
            np.testing.assert_allclose(
                features[:, group * 8 + field], expected, atol=1e-7
            )

    values[minute - 14] *= 1.5
    off_grid = horizon.panel(values, ASSETS, train=train)
    np.testing.assert_array_equal(off_grid["x"][rows], features)
    np.testing.assert_array_equal(off_grid["scale"][rows], result["scale"][rows])


@pytest.mark.parametrize(("minute", "train"), [(925, True), (959, False)])
def test_future_cannot_change_features_or_scale(minute, train):
    values = _prices()
    before = horizon.panel(values, ASSETS, train=train)
    rows = _row(before, minute)
    values[minute + 1 :] *= 1.3
    values[minute + 241] *= 1.2

    after = horizon.panel(values, ASSETS, train=train)
    np.testing.assert_array_equal(after["x"][rows], before["x"][rows])
    np.testing.assert_array_equal(after["scale"][rows], before["scale"][rows])
    assert np.all(after["target"][rows] > before["target"][rows] + 1_000)


def test_target_uses_next_minute_entry_and_241_minute_terminal():
    decision = 959
    values = np.full((1202, len(ASSETS)), 100.0)
    values[decision] = 80
    values[decision + 1] = [110, 90, 125]
    values[decision + 240] = 200
    values[decision + 241] = [121, 99, 125]
    values[decision + 242] = 50

    result = horizon.panel(values, ASSETS, train=False)
    np.testing.assert_array_equal(result["minute"], [decision] * len(ASSETS))
    np.testing.assert_allclose(result["target"], [1000, 1000, 0])


def test_drop_includes_every_post_entry_minute_through_terminal():
    decision = 959
    breach_minutes = np.arange(decision + 2, decision + 242)
    assets = ASSETS + tuple(f"ASSET{i:03d}USDT" for i in range(len(breach_minutes)))
    values = np.full((1202, len(assets)), 100.0)
    values[breach_minutes, np.arange(len(ASSETS), len(assets))] = 99.5
    values[decision, 0] = 99.0
    values[decision + 242, 1] = 99.0
    values[decision + 2, 2] = np.nextafter(99.5, np.inf)

    result = horizon.panel(values, assets, train=False)
    np.testing.assert_array_equal(result["drop"][: len(ASSETS)], [False, False, False])
    assert result["drop"][len(ASSETS) :].all()


@pytest.mark.parametrize(
    ("shape", "assets"),
    [
        ((1201,), ASSETS),
        ((1201, 2), ASSETS),
        ((1200, 3), ASSETS),
    ],
    ids=["rank", "asset-count", "history-length"],
)
def test_rejects_invalid_panel_shape(shape, assets):
    with pytest.raises(ValueError, match="invalid horizon inputs"):
        horizon.panel(np.ones(shape), assets, train=False)


@pytest.mark.parametrize("bad_price", [np.nan, np.inf, 0.0, -1.0])
def test_rejects_invalid_prices_even_off_feature_grid(bad_price):
    values = _prices(1201)
    values[1, 0] = bad_price
    with pytest.raises(ValueError, match="invalid horizon inputs"):
        horizon.panel(values, ASSETS, train=False)


def test_rejects_duplicate_assets():
    with pytest.raises(ValueError, match="bad market panel"):
        horizon.panel(_prices(1201), ("BTCUSDT", "ETHUSDT", "ETHUSDT"), train=False)
