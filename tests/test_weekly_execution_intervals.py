"""scripts.weekly_execution_data.parse 的内存合成契约测试。"""
from datetime import UTC, datetime
import io
import zipfile

import pytest

from scripts.weekly_execution_data import parse

DAY = "2025-01-15"
NAME = f"BTCUSDT-1m-{DAY}.zip"
CSV_MEMBER = f"BTCUSDT-1m-{DAY}.csv"
MIDNIGHT = int(datetime.fromisoformat(DAY).replace(tzinfo=UTC).timestamp() * 1000)


def _row(minute, close_offset=59_999, base=2.0, quote=None):
    """构造单条 12 列合成 K 线 CSV 行。"""
    start = MIDNIGHT + minute * 60_000
    low, opened, close, high = 100.0 + minute, 100.5 + minute, 101.0 + minute, 102.0 + minute
    q = 2.0 * close if quote is None else quote
    return ",".join(
        map(str, [start, opened, high, low, close, base, start + close_offset, q, 5, 0, 0, 0])
    )


def _zip_bytes(rows, member=CSV_MEMBER):
    """将行列表打包为内存中的单成员 ZIP 字节流。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(member, "\n".join(rows) + "\n")
    return buf.getvalue()


def test_parse_valid_reverse_and_outside_bars():
    """验证正常顺序、倒序以及越界 K 线被忽略时的解析结果。"""
    rows = [_row(i) for i in range(5)]
    expected = [
        dict(high=102.0 + i, low=100.0 + i, base=2.0, quote=2.0 * (101.0 + i))
        for i in range(5)
    ]
    assert parse(_zip_bytes(rows), NAME, DAY) == expected
    assert parse(_zip_bytes(reversed(rows)), NAME, DAY) == expected
    with_outside = [_row(-1), *rows, _row(5)]
    assert parse(_zip_bytes(with_outside), NAME, DAY) == expected


@pytest.mark.parametrize(
    ("rows", "member", "match"),
    [
        ([_row(i) for i in range(1, 5)], CSV_MEMBER, "Missing one or more execution minutes"),
        ([_row(0), _row(0), *(_row(i) for i in range(1, 5))], CSV_MEMBER, "Bad minute boundary"),
        ([_row(0, close_offset=60_000), *(_row(i) for i in range(1, 5))], CSV_MEMBER, "Bad minute boundary"),
        ([_row(0, base=0.0), *(_row(i) for i in range(1, 5))], CSV_MEMBER, "Bad price or volume"),
        ([_row(0, quote=210.0), *(_row(i) for i in range(1, 5))], CSV_MEMBER, "Bad price or volume"),
        ([_row(0, quote=190.0), *(_row(i) for i in range(1, 5))], CSV_MEMBER, "Bad price or volume"),
        ([_row(i) for i in range(5)], "wrong.csv", "Unexpected CSV structure"),
    ],
)
def test_parse_rejects_boundary_cases(rows, member, match):
    """验证缺失首分钟、重复、收盘时间错误、零成交量、均价越界与成员名错误均被拒绝。"""
    with pytest.raises(ValueError, match=match):
        parse(_zip_bytes(rows, member=member), NAME, DAY)
