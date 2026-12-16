"""tests.test_blind_weekly_features 的合成契约测试（仅用标准库与 pytest）。"""
from datetime import date, timedelta
import math
from types import SimpleNamespace
import pytest
from scripts.weekly_blind_forest import examples, signal_vector

D0 = date(2025, 1, 1)


def _make_bars(days, price_fn=None):
    """构造从 D0 起连续 days 天的合成日线映射。"""
    bars = {}
    for i in range(days):
        c = 100.0 * (1.006 ** i) * (1.0 + 0.01 * math.sin(i)) if price_fn is None else price_fn(i)
        bars[D0 + timedelta(days=i)] = SimpleNamespace(
            close=c, high=c * 1.02, low=c * 0.98, quote=1000.0 + 25.0 * i
        )
    return bars


def _is_finite_vec(vec):
    """校验特征向量至少 9 维且全为有限数值。"""
    return len(vec) >= 9 and all(not isinstance(x, bool) and math.isfinite(x) for x in vec)


def test_signal_vector_logs_and_flat_ohlc():
    """校验原始对数特征匹配、常数 OHLC 返回有限值且无除零异常。"""
    bars = _make_bars(95)
    cutoff = D0 + timedelta(days=90)
    vec = signal_vector(bars, cutoff)
    assert _is_finite_vec(vec)
    for idx, lag in enumerate((7, 28, 84)):
        assert vec[idx] == pytest.approx(math.log(bars[cutoff].close / bars[cutoff - timedelta(days=lag)].close))
    assert vec[3] > 0.0 and -1.0 < vec[4] <= 0.0

    flat = {
        D0 + timedelta(days=i): SimpleNamespace(close=100.0, high=100.0, low=100.0, quote=1000.0)
        for i in range(95)
    }
    flat_vec = signal_vector(flat, cutoff)
    assert _is_finite_vec(flat_vec)
    assert list(flat_vec[:5]) == pytest.approx([0.0] * 5)


def test_signal_causality_and_quote_turnover_sensitivity():
    """校验未来 K 线不改变截止日特征，且最新成交额变化会改变扩展特征。"""
    cutoff = D0 + timedelta(days=90)
    base = _make_bars(91)
    v_base = signal_vector(base, cutoff)

    with_future = dict(base)
    for k in range(1, 12):
        with_future[cutoff + timedelta(days=k)] = SimpleNamespace(close=9999.0 * k, high=12000.0 * k, low=1.0, quote=1e9)
    assert list(signal_vector(with_future, cutoff)) == pytest.approx(list(v_base))

    altered = dict(base)
    b = altered[cutoff]
    altered[cutoff] = SimpleNamespace(close=b.close, high=b.high, low=b.low, quote=b.quote * 500.0)
    v_altered = signal_vector(altered, cutoff)
    assert _is_finite_vec(v_altered)
    assert list(v_altered[:5]) == pytest.approx(list(v_base[:5]))
    assert any(not math.isclose(a, b0) for a, b0 in zip(v_altered[5:], v_base[5:]))


def test_examples_single_asset_horizon_and_post_end_isolation():
    """校验单资产样本生成、严格 d+8<end 边界、标签公式与 end 后价格隔离。"""
    def price_fn(i):
        if i <= 95:
            return 100.0 * (1.01 ** i)
        return 100.0 * (1.01 ** 89) if i == 96 else 100.0 * (1.01 ** 90) * 1.002

    bars = _make_bars(105, price_fn=price_fn)
    end = D0 + timedelta(days=98)  # 仅 d=87..89 满足 d+8 < 98，d=90 (98<98) 须排除
    rows = examples({"BTC": bars}, D0, end)
    assert [r[0] for r in rows] == [D0 + timedelta(days=k) for k in (87, 88, 89)]
    assert all(r[1] == "BTC" for r in rows)
    assert [r[3] for r in rows] == [1, 0, 0]
    for d, _, vec, _ in rows:
        assert list(vec) == pytest.approx(list(signal_vector(bars, d - timedelta(days=2))))

    mutated = dict(bars)
    for i in range(98, 105):
        mutated[D0 + timedelta(days=i)] = SimpleNamespace(close=1e6, high=2e6, low=1.0, quote=1e9)
    rows_mut = examples({"BTC": mutated}, D0, end)
    assert len(rows_mut) == len(rows)
    for (d1, s1, v1, y1), (d2, s2, v2, y2) in zip(rows, rows_mut):
        assert (d1, s1, y1) == (d2, s2, y2) and list(v1) == pytest.approx(list(v2))


def test_examples_skips_gaps_without_ignoring_missing_candles():
    """校验历史或标签窗口缺口均跳过受影响样本，绝不忽略缺失 K 线。"""
    end = D0 + timedelta(days=96)  # 完整时仅 d = D0 + 87d 满足 d+8 = D0+95 < D0+96
    full = _make_bars(96, price_fn=lambda i: 100.0 * (1.01 ** i))
    assert len(examples({"BTC": full}, D0, end)) == 1
    for missing_day in (50, 95):  # 50 位于特征窗 [d-86, d-2]，95 位于标签日 d+8
        gapped = dict(full)
        del gapped[D0 + timedelta(days=missing_day)]
        assert examples({"BTC": gapped}, D0, end) == []
