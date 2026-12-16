"""针对 scripts.research_weekly_staged 的确定性合成单元测试。"""

import math
from datetime import date, datetime, timezone

import pytest

from scripts.research_weekly_staged import parse_candles, target

D0, D1, D2, D3 = date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 4)


def _row(
    d: date,
    low: float = 10.0,
    high: float = 12.0,
    o: float = 10.5,
    c: float = 11.5,
    vol: float = 5.0,
    off: int = 0,
) -> list[float]:
    """构造单日合成 K 线行 [timestamp_in_seconds, low, high, open, close, base_volume]。"""
    ts = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) + off
    return [ts, low, high, o, c, vol]


def test_target_arms_and_crossover_boundary() -> None:
    """验证三种仓位臂、flat 状态及 stage_vol 严格上穿边界。"""
    assert target("stage_vol", True, 0.0, False, 100.0, None) == pytest.approx(0.02)
    assert target("stage_vol", True, 0.0, True, 99.0, 100.0) == pytest.approx(0.02)
    assert target("stage_vol", True, 0.0, True, 100.0, 100.0) == pytest.approx(0.02)
    assert target("stage_vol", True, 0.0, True, 100.01, 100.0) == pytest.approx(0.08)

    for held, anchor in ((False, None), (True, 100.0)):
        assert target("fixed4_vol", True, 0.0, held, 105.0, anchor) == pytest.approx(0.04)
        assert target("full_vol", True, 0.0, held, 105.0, anchor) == pytest.approx(0.08)


def test_target_volatility_cap_and_eligibility() -> None:
    """验证波动率上限 (.002/sigma)、sigma=0 保留原值及 False 资格归零。"""
    assert target("stage_vol", True, 0.05, False, 100.0, None) == pytest.approx(0.02)
    assert target("stage_vol", True, 0.05, True, 105.0, 100.0) == pytest.approx(0.04)
    assert target("fixed4_vol", True, 0.05, True, 105.0, 100.0) == pytest.approx(0.04)
    assert target("full_vol", True, 0.05, True, 105.0, 100.0) == pytest.approx(0.04)

    for arm in ("stage_vol", "fixed4_vol", "full_vol"):
        assert target(arm, True, 0.2, True, 105.0, 100.0) == pytest.approx(0.01)
        assert target(arm, False, 0.0, True, 105.0, 100.0) == pytest.approx(0.0)
        assert target(arm, False, 0.05, False, 100.0, None) == pytest.approx(0.0)


def test_parse_candles_reverse_order_and_out_of_range() -> None:
    """验证倒序与超范围行过滤、次日午夜收盘日期键及正 quote 校验。"""
    rows = [
        _row(D3, low=30.0, high=35.0, o=31.0, c=34.0, vol=2.0),  # end 当日应被过滤
        _row(D2, low=20.0, high=25.0, o=21.0, c=24.0, vol=4.0),
        _row(D1, low=10.0, high=15.0, o=11.0, c=14.0, vol=3.0),
        _row(D0, low=5.0, high=9.0, o=6.0, c=8.0, vol=1.0),      # start 之前应被过滤
    ]
    candles = parse_candles(rows, D1, D3)
    assert set(candles.keys()) == {D2, D3}

    c1, c2 = candles[D2], candles[D3]
    assert (c1.low, c1.high, c1.close) == (10.0, 15.0, 14.0)
    assert (c2.low, c2.high, c2.close) == (20.0, 25.0, 24.0)
    assert c1.quote == pytest.approx(30.0)
    assert c2.quote == pytest.approx(80.0)
    assert c1.quote > 0 and c2.quote > 0


@pytest.mark.parametrize(
    "rows",
    [
        [_row(D1)],                                      # 缺失范围内日期
        [_row(D1), _row(D1), _row(D2)],                  # 范围内日期重复
        [_row(D1, off=3600), _row(D2)],                  # 时间戳未按午夜秒对齐
        [_row(D1, c=math.nan), _row(D2)],                # 非有限价格 NaN
        [_row(D1, high=math.inf), _row(D2)],             # 非有限价格 Inf
        [_row(D1, low=15.0, high=12.0), _row(D2)],       # 无效价格 low > high
        [_row(D1, low=0.0), _row(D2)],                   # 无效价格 zero
        [_row(D1, low=-1.0), _row(D2)],                  # 无效价格 negative
        [_row(D1, vol=0.0), _row(D2)],                   # 零成交量
        [_row(D1, vol=-2.0), _row(D2)],                  # 负成交量
    ],
)
def test_parse_candles_integrity_errors(rows: list[list[float]]) -> None:
    """验证缺日、重日、秒未对齐、非有限/无效价格及零负成交量抛出 ValueError。"""
    with pytest.raises(ValueError):
        parse_candles(rows, D1, D3)
