"""scripts/weekly_payoff_model.py 的合成确定性 pytest 测试。"""
import math
from types import SimpleNamespace
import pytest
from scripts.weekly_payoff_model import DAY, fit_both, fit_ridge, flow_features, infer, samples, solve, standard


def _bar(buyer_quote=75.0, quote=100.0, trades=10, close=100.0):
    return SimpleNamespace(buyer_quote=buyer_quote, quote=quote, trades=trades, close=close)


def test_flow_features_cutoff_shift_and_no_fabrication():
    cutoff = 30 * DAY
    bars = {cutoff - i * DAY: _bar() for i in range(28)}
    bars[cutoff + DAY] = _bar(1e12, 1e12, 10**9, 1e9)
    bars[cutoff + 5 * DAY] = _bar(0.0, 1e-6, 1, 1.0)
    base = flow_features(bars, cutoff)
    assert base == pytest.approx([0.5, 0.5, 0.0])

    # 极端未来数据变动不得影响 cutoff 特征。
    bars[cutoff + DAY] = _bar(1.0, 1e9, 1, 1.0)
    assert flow_features(bars, cutoff) == pytest.approx(base)

    # 移动最近已知 quote：对 7d 影响大于 28d，且成交笔数特征不变。
    bars[cutoff] = _bar(buyer_quote=75.0, quote=200.0, trades=10)
    shifted = flow_features(bars, cutoff)
    assert shifted[0] == pytest.approx(2 * (7 * 75.0) / 800.0 - 1.0)
    assert abs(shifted[0] - base[0]) > abs(shifted[1] - base[1])
    assert shifted[2] == pytest.approx(base[2])

    # 缺失历史 K 线直接报错，不伪造体量数据。
    del bars[cutoff - 27 * DAY]
    with pytest.raises(KeyError):
        flow_features(bars, cutoff)


def test_standard_clipping_and_shape_guard():
    assert standard([1.0, 100.0, -100.0], [1.0, 0.0, 0.0], [2.0, 2.0, 2.0]) == [0.0, 4.0, -4.0]
    with pytest.raises(ValueError):
        standard([1.0], [0.0, 0.0], [1.0, 1.0])


def test_fit_ridge_closed_form_zero_variance_and_labels():
    # 单输入解析解校验：独立二元标签 y 与 [-0.25, 0.25] 截断对数收益。
    fitted = fit_ridge([([0.0], 0.0, -0.6), ([2.0], 1.0, 0.1)])
    assert fitted["mu"] == pytest.approx([1.0]) and fitted["sd"] == pytest.approx([1.0])
    assert fitted["beta"][0] == pytest.approx([0.5, -0.075])
    assert fitted["beta"][1] == pytest.approx([0.4, 0.14])
    assert fitted["beta"][1][0] != pytest.approx(fitted["beta"][1][1])
    assert infer(fitted, [2.0]) == pytest.approx((0.9, 0.065))
    assert infer(fitted, [20.0])[0] == 1.0 and infer(fitted, [-20.0])[0] == 0.0

    # 零方差特征：sd 回退为 1.0，岭惩罚防止奇异且斜率为 0。
    zv = fit_ridge([([0.0, 5.0], 0.0, -0.1), ([2.0, 5.0], 1.0, 0.1)])
    assert zv["sd"] == pytest.approx([1.0, 1.0])
    assert zv["beta"][1] == pytest.approx([0.4, 0.08]) and zv["beta"][2] == pytest.approx([0.0, 0.0])
    assert infer(zv, [2.0, 999.0]) == pytest.approx(infer(zv, [2.0, -999.0]))
    with pytest.raises(ValueError, match="Singular system"):
        solve([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]])


def test_samples_and_fit_both_training_only_and_cutoff():
    d1, d2 = 40 * DAY, 80 * DAY
    bars = {d - i * DAY: _bar() for d in (d1 - 2 * DAY, d2 - 2 * DAY) for i in range(28)}
    for offset in (-DAY, 0 * DAY):
        bars[d1 + offset] = _bar(1e9, 1e9, 10**8, 500.0)
    bars[d1 + DAY] = _bar(1e9, 1e9, 10**8, 100.0)
    bars[d1 + 8 * DAY] = _bar(1e9, 1e9, 10**8, 100.0 * math.exp(0.1))
    bars[d2 + DAY], bars[d2 + 8 * DAY] = _bar(close=100.0), _bar(close=100.0 * math.exp(-0.1))

    rows = [(d1, "SYM", [float(i) for i in range(15)], 1.0),
            (d2, "SYM", [float(i + 2) for i in range(15)], 0.0)]
    tape = {"SYM": bars}
    enriched = samples(tape, rows)
    assert len(enriched[0][0]) == 18 and enriched[0][0][15:] == pytest.approx([0.5, 0.5, 0.0])
    assert enriched[0][2] == pytest.approx(0.1) and enriched[1][2] == pytest.approx(-0.1)

    model = fit_both(tape, rows)
    assert len(model["flow"]["beta"]) == 19 and len(model["no_flow"]["beta"]) == 16
    assert model["log_prior"] == pytest.approx(0.0)
    mu_train = list(model["flow"]["mu"])
    infer(model["flow"], [999.0] * 18)
    assert model["flow"]["mu"] == mu_train
