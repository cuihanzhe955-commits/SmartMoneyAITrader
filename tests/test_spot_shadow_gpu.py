"""CPU-only independent verification of the GPU export interface, clocks and economic gate."""

import numpy as np
import pytest

from scripts import spot_shadow_data as ds, spot_shadow_gpu as gpu, spot_shadow_gpu_score as score


def zero_member():
    out = {}
    for i, (a, b) in enumerate(zip(gpu.SHAPE[:-1], gpu.SHAPE[1:], strict=True)):
        out[f"{i * 2}.weight"] = np.zeros((b, a), dtype=np.float32)
        out[f"{i * 2}.bias"] = np.zeros(b, dtype=np.float32)
    return out


def test_every_member_contributes_and_disagreement_is_visible():
    a = zero_member()
    b = zero_member()
    a["4.bias"][0] = 1
    b["4.bias"][0] = -2
    x = np.ones((7, 64), dtype=np.float32)
    actual = gpu.ensemble([a, b], x, np.full(7, 10))
    np.testing.assert_allclose(actual[:, 0], -5)
    np.testing.assert_allclose(actual[:, 1], 0.5)
    np.testing.assert_allclose(actual[:, 5], 15)
    np.testing.assert_allclose(actual[:, 2], 10 * np.log(2))
    np.testing.assert_allclose(actual[:, 3:5], 0.5)
    with pytest.raises(ValueError):
        gpu.ensemble([], x, np.ones(7))
    with pytest.raises(ValueError):
        gpu.forward(a, x[:, :63])


def test_legacy_first_window_matches_exact_price_features_without_next_bar(monkeypatch):
    bars = 100 * np.exp(np.arange(72)[:, None] * np.array([0.0001, -0.0002, 0.0003]))
    names = ["BTCUSDT", "ETHUSDT", "X"]
    seen = []

    def trace(members, x):
        seen.append(x.copy())
        y = np.zeros((len(x), 4))
        y[:, 0] = x[:, -1, 0]
        return y, np.ones(len(x))

    monkeypatch.setattr(gpu.old, "predict", trace)
    minutes = np.array([61] * 3 + [66] * 3)
    expected = gpu.tcn_predict([], bars, names, minutes)
    for i in range(3):
        features = ds.features(bars[44:62, i], bars[44:62, 0])
        np.testing.assert_array_equal(seen[i][0], features)
    bars[62:] *= 1.6
    np.testing.assert_array_equal(expected[:3], gpu.tcn_predict([], bars, names, minutes)[:3])
    with pytest.raises(ValueError):
        gpu.tcn_predict([], bars, names, np.array([61, 62, 61]))


def test_cost_proxy_keeps_signals_fixed_and_no_trades_are_not_profit():
    pred = np.array([5.0, 60.0, 85.0])
    delay = np.array([0.3, 0.009, -0.002])
    lane = score.cost_proxy(pred, delay)
    assert lane["n"] == 2 and lane["conditional_bp"] == pytest.approx(35)
    assert lane["base"]["mean_bp"] < 0
    assert lane["stress"]["mean_bp"] < lane["base"]["mean_bp"]
    assert lane["base"]["ex_best_bp"] < lane["base"]["mean_bp"]
    below = score.cost_proxy(np.array([lane["min_required_bp"]]), np.array([0.2]))
    assert below["n"] == 0 and below["base"]["mean_bp"] is None
    with pytest.raises(ValueError):
        score.cost_proxy(np.array([60.0]), np.array([np.nan]))


def test_accuracy_counts_abstentions_and_handles_imbalanced_days():
    y = np.array([10.0, 10.0, 20.0, -1.0, 0.0])
    q = score.quality(y, np.array([1.0, 1.0, 0.0, 2.0, 100.0]))
    assert q["correct"] == 2 and q["moving"] == 4 and q["n"] == 5
    assert q["accuracy"] == 0.5 and q["balanced"] == pytest.approx(1 / 3)
    assert q["down_mae"] == 3.0
    pair = score.paired_mae(y, y, np.zeros_like(y), np.array([1, 1, 1, 1, 2]))
    assert pair["n"] == 2 and pair["better_days"] == 1 and pair["mean"] == pytest.approx(-5.125)


def test_cost_and_return_both_must_pass_every_month_and_never_arm():
    metrics = dict(
        legacy=dict(mae=2, accuracy=0.45),
        estimate=dict(mae=1, accuracy=0.56, proxy=dict(n=30, stress=dict(mean_bp=0.001))),
        zero=dict(mae=1.4),
        reversal=dict(accuracy=0.44),
        constant_best=0.53,
    )
    status = score.gate({"a": metrics}, metrics)
    assert status["research_only"] and not status["profit_verified"] and status["execution"] == "none"
    metrics["estimate"]["proxy"]["n"] = 29
    metrics["estimate"]["accuracy"] = 0.53
    metrics["estimate"]["mae"] = 1.4
    assert sorted(score.gate({"a": metrics}, metrics)["failed"]) == ["a:cost", "a:mae", "direction"]
