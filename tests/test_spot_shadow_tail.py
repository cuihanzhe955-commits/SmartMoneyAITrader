"""Isolated deterministic checks: indicators precede their labels, alerts have a fixed budget."""

import numpy as np
import pytest

from scripts import spot_shadow_tail as risk

CFG = {"assets": ["BTCUSDT", "ETHUSDT"], "bps": 50}


def test_forecast_uses_only_finished_bars_with_disjoint_targets():
    prices = np.full((171, 2), 100.0)
    original = risk.features(prices, CFG, "2025-02")
    prices[61, 0] = 99.5
    prices[65, 1] = 99.49
    prices[66, 0] = 97
    updated = risk.features(prices, CFG, "2025-02")
    np.testing.assert_array_equal(original.x[:2], updated.x[:2])
    np.testing.assert_array_equal(original.rms[:2], updated.rms[:2])
    np.testing.assert_array_equal(updated.minute[:4], [60, 60, 65, 65])
    assert updated.hit[:2].tolist() == [True, True]
    assert updated.shock[:2].tolist() == [True, False]
    assert updated.shock[2] and not updated.hit[3]
    assert np.all(np.diff(updated.minute[::2]) == 5)
    assert updated.minute[-1] + 5 < len(prices)
    assert np.isfinite(updated.x).all()


def test_sixth_bar_cannot_make_prior_window_a_hit():
    p = np.full((71, 2), 100.0)
    p[66:] = 95
    r = risk.features(p, CFG, "2025-03")
    np.testing.assert_array_equal(r.hit, [False, False, True, True])
    assert r.day.tolist() == [20250301] * 4


def test_interleaved_panel_keeps_asset_identity_and_uses_past_rms():
    p = np.full((70, 2), 100.0)
    p[60:, 1] = 101
    r = risk.features(p, CFG, "2025-02")
    assert r.rms.tolist() == pytest.approx([0, 100 / np.sqrt(15)])
    np.testing.assert_array_equal(r.x[:, -2:], np.eye(2))
    with pytest.raises(ValueError):
        risk.features(p[:65], CFG, "2025-02")
    p[58, 1] = float("nan")
    with pytest.raises(ValueError):
        risk.features(p, CFG, "2025-02")


def test_calibration_is_prior_only_and_threshold_cannot_be_reestimated_on_test():
    s = np.arange(200.0)
    y = s >= 180
    model = risk.calibrate(y, s)
    assert sum(model["counts"]) == 200 and sum(model["hits"]) == 20
    assert model["limit"] == pytest.approx(189.05)
    p, alert = risk.estimate(model, np.array([-200.0, 189, 190, 9999]))
    np.testing.assert_allclose(p, [1 / 22, 21 / 22, 21 / 22, 21 / 22])
    assert alert.tolist() == [False, False, True, True]
    assert risk.estimate(model, np.full(60, 190.0))[1].all()
    assert not risk.estimate(model, np.full(60, 189.0))[1].any()


def test_compare_by_asset_and_frozen_predictions_do_not_depend_on_labels():
    p = np.full((600, 2), 100.0)
    p[::7, 0] = 98
    cal = risk.features(p, CFG, "2024-12")
    score = np.tile([0.8, 0.1], len(cal.hit) // 2)
    config = risk.settings(cal, score, 2)
    assert config[0]["incidence"] > config[1]["incidence"]
    before = risk.compare(cal, score, config)
    cal.hit[:] = False
    cal.shock[:] = False
    after = risk.compare(cal, score, config)
    for mode in risk.MODES:
        for first, second in zip(before[mode], after[mode]):
            np.testing.assert_array_equal(first, second)
    assert not before["incidence"][1].any()
    with pytest.raises(ValueError, match="universe"):
        risk.compare(cal, score, config[:1])


def test_every_missed_first_minute_and_false_alarm_is_counted():
    hit = np.array([1, 1, 0, 0, 1], dtype=bool)
    first = np.array([1, 0, 0, 0, 1], dtype=bool)
    flag = np.array([0, 1, 1, 0, 1], dtype=bool)
    p = np.array([0.1, 0.8, 0.8, 0.1, 0.8])
    s = risk.summary(hit, first, (p, flag, p))
    assert (s["n"], s["hits"], s["caught"], s["missed"], s["false_positives"]) == (5, 3, 2, 1, 1)
    assert s["precision"] == s["recall"] == 2 / 3
    assert s["immediate_missed"] == s["immediate_caught"] == 1
    assert s["false_positive_rate"] == 0.5
    assert s["brier"] == pytest.approx((0.81 + 0.04 + 0.64 + 0.01 + 0.04) / 5)
    assert s["raw_ap"] == pytest.approx(2 / 3 * 2 / 3 + 0.6 / 3)
    assert risk.ap(hit, np.zeros(5)) == pytest.approx(0.6)
    assert risk.ap(np.zeros(5, dtype=bool), p) is None


def test_day_resampling_is_paired_and_not_currency_level():
    day = np.array([20250101, 20250101, 20250101, 20250102])
    y = np.zeros(4, dtype=bool)
    prob = np.array([0.1, 0.1, 0.1, 0.5])
    base = np.full(4, 0.2)
    evidence = risk.paired_days(y, prob, base, day)
    assert evidence["n"] == 2 and evidence["improved"] == 1
    assert evidence["delta"] == pytest.approx((0.01 + 0.25) / 2 - 0.04)
    assert evidence == risk.paired_days(y, prob, base, day)
    assert evidence["bounds"] == pytest.approx([-0.03, 0.21])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hits", 49),
        ("brier", 0.04),
        ("alert_rate", 0.08001),
        ("false_positive_rate", 0.081),
        ("recall", 0.1),
        ("precision", None),
    ],
)
def test_no_success_by_missing_positive_events_or_changing_budget(key, value):
    row = {
        "hits": 100,
        "brier": 0.01,
        "alert_rate": 0.05,
        "false_positive_rate": 0.02,
        "recall": 0.4,
        "precision": 0.6,
    }
    data = {
        "neural": row,
        "incidence": {"brier": 0.06},
        "rms15": {"brier": 0.04, "recall": 0.4, "precision": 0.6},
    }
    month = {"test": data}
    good = risk.verdict(month, data, {"bounds": [-0.03, -0.01]})
    assert good["eligible_for_risk_research"] and good["execution"] == "never"
    assert not risk.verdict(month, data, {"bounds": [-0.02, 0]})["eligible_for_risk_research"]
    row[key] = value
    assert not risk.verdict(month, data, {"bounds": [-0.03, -0.01]})["eligible_for_risk_research"]


def test_portable_predictor_returns_finite_probabilities():
    weights = {}
    for layer, m, n in [("0", 3, 24), ("2", 24, 12), ("4", 12, 1)]:
        weights[layer + ".weight"] = np.zeros((n, m))
        weights[layer + ".bias"] = np.zeros(n)
    negative = {**weights, "4.bias": np.array([-np.log(3)])}
    p = risk.predict([weights, negative], np.array([[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]]))
    np.testing.assert_allclose(p, [0.375, 0.375])
    with pytest.raises(ValueError):
        risk.calibrate(np.zeros(50), np.zeros(50))
