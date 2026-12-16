"""使用 tmp_path 合成 2023 年 spot 1d 归档夹具验证 learning feed 收件箱。"""
from datetime import date
import hashlib
import io
import zipfile

import pytest

from scripts.weekly_budget_data import Candle
from scripts.weekly_learning_data import Panel
from scripts.weekly_learning_feed import Incomplete, intake

EPOCH = date(1970, 1, 1)
BASE_END = date(2023, 2, 1)
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def _panel():
    bar = Candle(105.0, 95.0, 102.0, 1000.0, 10, 100.0)
    return Panel({s: {BASE_END: bar} for s in SYMBOLS}, [list(SYMBOLS)])


def _kline_row(day, *, close="102.0", micro=False, close_shift=0):
    units = 1_000_000 if micro else 1000
    span = 86400 * units
    opened = (day - EPOCH).days * span
    closed = opened + span - 1 + close_shift
    return f"{opened},100.0,105.0,95.0,{close},10.0,{closed},1000.0,10,5.0,500.0,0"


def _feb_rows():
    return [_kline_row(date(2023, 2, d)) for d in range(1, 29)]


def _write_archive(
    root, symbol, period, rows, *, extra=None, bad_hash=False, write_zip=True, write_check=True
):
    name = f"{symbol}-1d-{period}.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{symbol}-1d-{period}.csv", "\n".join(rows) + "\n")
        if extra:
            zf.writestr(*extra)
    raw = buf.getvalue()
    if write_zip:
        (root / name).write_bytes(raw)
    if write_check:
        digest_hex = "0" * 64 if bad_hash else hashlib.sha256(raw).hexdigest()
        (root / f"{name}.CHECKSUM").write_text(f"{digest_hex}  {name}\n", encoding="ascii")
    return name


def test_intake_extension_determinism_and_no_mutation(tmp_path):
    """支持 28 天 2 月月度与毫秒/微秒日度归档扩展，不修改原面板且链式哈希可复现并随修订变化。"""
    for symbol in SYMBOLS:
        _write_archive(tmp_path, symbol, "2023-02", _feb_rows())
        _write_archive(tmp_path, symbol, "2023-03-01", [_kline_row(date(2023, 3, 1), micro=False)])
        _write_archive(tmp_path, symbol, "2023-03-02", [_kline_row(date(2023, 3, 2), micro=True)])

    base = _panel()
    snapshot = {s: dict(bars) for s, bars in base.tape.items()}
    panel1, chain1, ev1 = intake(base, "m0", root=tmp_path, available=date(2023, 3, 3))
    panel2, chain2, ev2 = intake(base, "m0", root=tmp_path, available=date(2023, 3, 3))

    assert base.end == BASE_END
    assert base.tape == snapshot
    assert panel1.end == date(2023, 3, 3)
    assert len(panel1.tape["BTCUSDT"]) == 31
    assert chain1 == chain2
    assert ev1 == ev2
    assert len(chain1) == 31

    _write_archive(tmp_path, "BTCUSDT", "2023-03-01", [_kline_row(date(2023, 3, 1), close="103.0")])
    _, chain3, ev3 = intake(base, "m0", root=tmp_path, available=date(2023, 3, 3))

    assert chain3[date(2023, 3, 1)] == chain1[date(2023, 3, 1)]
    assert chain3[date(2023, 3, 2)] != chain1[date(2023, 3, 2)]
    assert chain3[date(2023, 3, 3)] != chain1[date(2023, 3, 3)]
    assert ev3["BTCUSDT-1d-2023-03-01.zip"] != ev1["BTCUSDT-1d-2023-03-01.zip"]


@pytest.mark.parametrize(
    ("period", "rows", "kwargs", "available", "exc", "match"),
    [
        ("2023-02-01", [_kline_row(date(2023, 2, 1))], {"bad_hash": True}, date(2023, 2, 2), ValueError, "Checksum mismatch"),
        ("2023-02", _feb_rows()[:-1], {}, date(2023, 3, 1), ValueError, "Incomplete period"),
        ("2023-02-01", [_kline_row(date(2023, 2, 1))], {"write_check": False}, date(2023, 2, 2), Incomplete, "Waiting for"),
        ("2023-02-01", [_kline_row(date(2023, 2, 1))], {"write_zip": False}, date(2023, 2, 2), Incomplete, "Waiting for"),
        ("2023-02-01", [_kline_row(date(2023, 2, 1), close_shift=1)], {}, date(2023, 2, 2), ValueError, "full UTC day"),
        ("2023-03-05", [_kline_row(date(2023, 3, 5))], {}, date(2023, 3, 5), ValueError, "unclosed period"),
        ("2023-02-01", [_kline_row(date(2023, 2, 1))], {"extra": ("extra.txt", "x")}, date(2023, 2, 2), ValueError, "Unexpected CSV container"),
    ],
)
def test_intake_archive_validation_errors(tmp_path, period, rows, kwargs, available, exc, match):
    """验证哈希不匹配、残缺月度、成对文件缺失、UTC 收盘漂移、超前日期与异常压缩成员。"""
    _write_archive(tmp_path, "BTCUSDT", period, rows, **kwargs)
    with pytest.raises(exc, match=match):
        intake(_panel(), "m0", root=tmp_path, available=available)


def test_intake_partial_symbol_set_raises_incomplete(tmp_path):
    """仅提供部分标的日线时抛出 Incomplete。"""
    _write_archive(tmp_path, "BTCUSDT", "2023-02-01", [_kline_row(date(2023, 2, 1))])
    with pytest.raises(Incomplete, match="missing"):
        intake(_panel(), "m0", root=tmp_path, available=date(2023, 2, 2))


def test_intake_duplicate_month_day_overlap_raises_value_error(tmp_path):
    """同一标的同时存在月度与日度重叠日期时拒绝录入。"""
    _write_archive(tmp_path, "BTCUSDT", "2023-02", _feb_rows())
    _write_archive(tmp_path, "BTCUSDT", "2023-02-15", [_kline_row(date(2023, 2, 15))])
    with pytest.raises(ValueError, match="Overlapping day/month"):
        intake(_panel(), "m0", root=tmp_path, available=date(2023, 3, 1))
