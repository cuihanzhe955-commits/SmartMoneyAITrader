"""合成单元测试：覆盖 scripts.weekly_blind_eval 的指标、区间与门控逻辑。"""

from datetime import date, timedelta
import pytest
from scripts.weekly_blind_eval import block_interval, forecast_gate, metrics


def _make_records(rows):
    """按周间隔（可选同日多资产）构造合成评估记录。"""
    base = date(2025, 1, 6)
    return [
        {
            "day": (base + timedelta(days=7 * w)).isoformat(),
            "symbol": s, "y": y, "legacy": leg, "enriched": enr, "forest5": f5, "prior": pri,
        }
        for w, s, y, leg, enr, f5, pri in rows
    ]


def _alternating(n):
    """生成 n 周 0.8/0.2 完美匹配交替结果且 legacy/prior 为 0.5 的记录。"""
    return _make_records([
        (w, "A", w % 2, 0.5, 0.8 if w % 2 else 0.2, 0.8 if w % 2 else 0.2, 0.5)
        for w in range(n)
    ])


def test_metrics_exact_error_and_threshold_equality():
    """验证精确 Brier 误差、0.5 阈值边界及同日多资产统计。"""
    recs = _make_records([
        (0, "A", 1, 0.5, 0.5, 0.8, 0.2),
        (0, "B", 0, 0.5, 0.5, 0.2, 0.2),
        (1, "A", 0, 0.4, 0.49, 0.1, 0.6),
        (2, "A", 1, 0.9, 0.8, 0.5, 0.7),
    ])
    res = metrics(recs)
    assert res["n"] == 4 and res["full"] == 3
    assert res["brier"] == pytest.approx(
        {"legacy": 0.1675, "enriched": 0.195025, "forest5": 0.085, "prior": 0.2825}
    )
    assert res["accuracy"] == pytest.approx(
        {"legacy": 0.75, "enriched": 0.75, "forest5": 1.0, "prior": 0.5}
    )


def test_block_interval_deterministic_and_constant_delta():
    """验证固定种子区间确定性及恒定配对损失差时上下界相等。"""
    const_rows = [
        (i // 2 if i < 8 else i - 4, f"S{i % 2}", i % 2, 0.5, 0.8 if i % 2 else 0.2, 0.5, 0.5)
        for i in range(12)
    ]
    recs = _make_records(const_rows)
    first, second = block_interval(recs), block_interval(recs)
    assert isinstance(first, tuple) and len(first) == 2 and first == second
    assert first[0] == pytest.approx(-0.21) and first[1] == pytest.approx(-0.21)

    varied_rows = list(const_rows)
    varied_rows[1] = (0, "S1", 1, 0.5, 0.9, 0.5, 0.5)
    varied_rows[3] = (1, "S1", 1, 0.5, 0.6, 0.5, 0.5)
    lo, hi = block_interval(_make_records(varied_rows))
    assert lo < hi and block_interval(_make_records(varied_rows)) == (lo, hi)


def test_forecast_gate_passes_alternating_40_weeks():
    """40 周 0.8/0.2 完美匹配交替结果且优于 legacy/prior 0.5 时应通过。"""
    recs = _alternating(40)
    assert forecast_gate(recs) is True and block_interval(recs)[1] < 0.0


def test_forecast_gate_fails_under_30_records():
    """样本数不足 30 时即使 Brier 更优也必须拒绝。"""
    assert forecast_gate(_alternating(29)) is False


def test_forecast_gate_fails_when_all_forecasts_full_despite_better_brier():
    """所有预测均在 >=0.5 桶时即使 Brier 更优也必须拒绝。"""
    recs = _make_records([(w, "A", 1, 0.5, 0.9, 0.9, 0.5) for w in range(40)])
    assert metrics(recs)["full"] == 40
    assert metrics(recs)["brier"]["enriched"] < metrics(recs)["brier"]["legacy"]
    assert forecast_gate(recs) is False
