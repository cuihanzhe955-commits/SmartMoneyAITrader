from datetime import UTC, datetime

import pytest

from scripts.spot_minute_echo import reconcile

_MINUTE = 60_000_000
_ORIGIN = int(datetime(2026, 2, 1, tzinfo=UTC).timestamp()) * 1_000_000
_START = 1440
_END = 2880
_SIZE = 54
_DAY = "2026-02-02"


def _row(minute):
    timestamp = _ORIGIN + minute * _MINUTE
    return f"{timestamp},1,1,1,1,1,{timestamp + _MINUTE - 1},1,1,1,1,0".encode()


@pytest.fixture(scope="module")
def rows():
    return [_row(i) for i in range(28 * 1440)]


def _echo(rows, offset=_START):
    end = offset + _SIZE
    return rows[:end] + rows[offset:end] + rows[end:]


@pytest.mark.parametrize("offset", [_START, _START + 125, _END - _SIZE])
def test_accept_exact_echo(rows, offset):
    monthly = _echo(rows, offset)
    repaired, duplicate_count = reconcile(monthly, monthly[_START : _END + _SIZE], _DAY)
    assert repaired == rows
    assert duplicate_count == _SIZE
    assert len(monthly) == len(rows) + _SIZE


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("conflicting", "original bytes"),
        ("daily_mismatch", "daily rows differ"),
        ("gap", "does not permit|repeat count"),
        ("out_of_order", "attested UTC day"),
        ("extra_timestamp", "monthly grid"),
        ("wrong_close", "closing timestamp"),
        ("short_open", "16-digit"),
        ("trailing_data", "12 populated"),
    ],
)
def test_refuse_anomalies(rows, change, error):
    monthly = _echo(rows)
    duplicate_first = _START + _SIZE
    if change == "conflicting":
        monthly[duplicate_first] = monthly[duplicate_first].replace(b",1,", b",2,", 1)
    elif change == "gap":
        monthly.pop(_END + _SIZE + 3)
    elif change == "out_of_order":
        monthly[:2] = reversed(monthly[:2])
    elif change == "extra_timestamp":
        monthly[-1] = _row(len(rows))
    elif change == "wrong_close":
        opening = _ORIGIN + (_START + 1) * _MINUTE
        monthly[_START + 1] = monthly[_START + 1].replace(
            str(opening + _MINUTE - 1).encode(), str(opening + _MINUTE).encode()
        )
    elif change == "short_open":
        monthly[0] = monthly[0][1:]
    elif change == "trailing_data":
        monthly[-1] += b","
    daily = monthly[_START : _END + _SIZE]
    if change == "daily_mismatch":
        daily[0] = daily[0].replace(b",1,", b",2,", 1)
    with pytest.raises(ValueError, match=error):
        reconcile(monthly, daily, _DAY)


def test_refuse_wrong_day_or_no_echo(rows):
    monthly = _echo(rows)
    daily = monthly[_START : _END + _SIZE]
    with pytest.raises(ValueError, match="attested UTC day"):
        reconcile(monthly, daily, "2026-02-03")
    with pytest.raises(ValueError, match="canonical"):
        reconcile(monthly, daily, "20260202")
    with pytest.raises(ValueError, match="does not permit"):
        reconcile(rows, rows[_START:_END], _DAY)
