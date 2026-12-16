"""Reconcile an exact repeated block in a Binance spot minute archive."""

from calendar import monthrange
from datetime import date

__all__ = ["reconcile"]

_MINUTE = 60_000_000
_MINUTES_PER_DAY = 1440
_EPOCH = date(1970, 1, 1)


def _opening(row: bytes) -> int:
    fields = row.split(b",")
    if len(fields) != 12 or not all(fields):
        raise ValueError("expected 12 populated fields in a spot minute")
    opening, closing = fields[0], fields[6]
    if not all(len(field) == 16 and field.isdigit() for field in (opening, closing)):
        raise ValueError("expected 16-digit microsecond timestamps")
    minute = int(opening)
    if int(closing) != minute + _MINUTE - 1:
        raise ValueError("spot minute closing timestamp is inconsistent")
    return minute


def reconcile(
    month_rows: list[bytes], daily_rows: list[bytes], day: str
) -> tuple[list[bytes], int]:
    """Remove one exact repeat, corroborated by the raw archive for its UTC day."""
    target = date.fromisoformat(day)
    if target.isoformat() != day:
        raise ValueError("expected a canonical YYYY-MM-DD UTC date")
    month = target.replace(day=1)
    total = monthrange(month.year, month.month)[1] * _MINUTES_PER_DAY
    month_start = (month - _EPOCH).days * _MINUTES_PER_DAY * _MINUTE
    day_start = (target.day - 1) * _MINUTES_PER_DAY
    day_end = day_start + _MINUTES_PER_DAY
    extra = len(month_rows) - total
    if not 1 <= extra <= _MINUTES_PER_DAY:
        raise ValueError("monthly row count does not permit a repeated block")
    if len(daily_rows) != _MINUTES_PER_DAY + extra:
        raise ValueError("daily archive does not corroborate the repeat count")

    openings = [_opening(row) for row in month_rows]
    for index, opening in enumerate(openings):
        if opening != month_start + index * _MINUTE:
            break

    repeat_start = index - extra
    if not day_start <= repeat_start < index <= day_end:
        raise ValueError("repeat does not belong to the attested UTC day")
    if month_rows[repeat_start:index] != month_rows[index : index + extra]:
        raise ValueError("repeated rows do not match the original bytes")
    if month_rows[day_start : day_end + extra] != daily_rows:
        raise ValueError("raw monthly and daily rows differ for the attested day")
    unique = openings[:index] + openings[index + extra :]
    if any(
        opening != month_start + offset * _MINUTE
        for offset, opening in enumerate(unique)
    ):
        raise ValueError("reconciled rows do not cover the complete monthly grid")
    return month_rows[:index] + month_rows[index + extra :], extra
