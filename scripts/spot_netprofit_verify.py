"""Independently reconcile the frozen four-hour spot signal ledger."""

from datetime import UTC, datetime, timedelta
from itertools import pairwise
from numbers import Real

import numpy as np

_CAPITAL = 400.0
_TICKET = 25.0
_FEE = 0.001
_BASE_SLIP = 0.0015
_MINUTE_MS = 60_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_TOLERANCE = 1e-7


def _entry_week(stamp):
    try:
        entry = _EPOCH + timedelta(milliseconds=stamp + _MINUTE_MS)
    except OverflowError as exc:
        raise ValueError("decision timestamp outside calendar range") from exc
    year, week, _ = entry.isocalendar()
    return f"{year}-W{week:02d}"


def _expected_book(groups, slip, tickets):
    cash = peak = _CAPITAL
    gross = fees = slippage = drawdown = 0.0
    weekly = {}
    for prices, qty, week in groups:
        entry_mid = qty * prices[0]
        exit_mid = qty * prices[-1]
        entry_fill = entry_mid * (1 + slip)
        exit_fill = exit_mid * (1 - slip)
        paid = float(entry_fill.sum() * (1 + _FEE))
        if paid > cash + _TOLERANCE:
            raise ValueError("insufficient cash for signal group")
        liquidation = (prices @ (qty * (1 - slip))) * (1 - _FEE)
        marks = liquidation - paid
        equity = cash + marks
        peaks = np.maximum.accumulate(np.maximum(equity, peak))
        drawdown = max(drawdown, float((1 - equity / peaks).max()))
        peak = float(peaks[-1])
        pnl = float(marks[-1])
        cash += pnl
        gross += float((exit_mid - entry_mid).sum())
        fees += float((entry_fill + exit_fill).sum() * _FEE)
        slippage += float((entry_mid + exit_mid).sum() * slip)
        weekly[week] = weekly.get(week, 0.0) + pnl

    net = cash - _CAPITAL
    best_week = max(weekly, key=weekly.get) if weekly else None
    return {
        "tickets": tickets,
        "groups": len(groups),
        "gross": gross,
        "fee": fees,
        "slip": slippage,
        "net": net if tickets else None,
        "cash": cash,
        "return_pct": net * 100 / _CAPITAL if tickets else None,
        "drawdown_pct": drawdown * 100 if tickets else None,
        "best_week": best_week,
        "without_best_week": net - weekly[best_week] if len(weekly) > 1 else None,
        "weekly": weekly,
    }


def _compare(actual, expected, field):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{field}: incorrect fields")
        for key, value in expected.items():
            _compare(actual[key], value, f"{field}.{key}")
        return

    if isinstance(expected, float):
        if isinstance(actual, Real) and not isinstance(actual, bool):
            try:
                if abs(actual - expected) <= _TOLERANCE:
                    return
            except OverflowError:
                pass
    elif type(actual) is type(expected) and actual == expected:
        return
    raise ValueError(f"{field}: ledger mismatch, expected {expected!r}, got {actual!r}")


def verify(stamps, paths, flags, book):
    """Compare both signal books against decision epochs, price paths and flags."""
    if not isinstance(stamps, np.ndarray) or stamps.ndim != 1 or stamps.dtype != np.int64:
        raise ValueError("expected one-dimensional int64 decision timestamps")
    if (
        not isinstance(paths, np.ndarray)
        or paths.shape != (len(stamps), 241, 8)
        or paths.dtype != np.float64
        or not np.isfinite(paths).all()
        or (paths <= 0).any()
    ):
        raise ValueError("invalid price paths")
    if not isinstance(flags, np.ndarray) or flags.shape != (len(stamps), 8) or flags.dtype != np.bool_:
        raise ValueError("invalid signal flags")
    epochs = stamps.tolist()
    if any(end - start < 240 * _MINUTE_MS for start, end in pairwise(epochs)):
        raise ValueError("overlapping or unsorted decision timestamps")

    groups = []
    for index in np.flatnonzero(flags.any(axis=1)):
        prices = paths[index][:, flags[index]]
        qty = (_TICKET / ((1 + _BASE_SLIP) * (1 + _FEE))) / prices[0]
        groups.append((prices, qty, _entry_week(epochs[index])))
    tickets = int(flags.sum())
    _compare(
        book,
        {
            "base": _expected_book(groups, _BASE_SLIP, tickets),
            "stress": _expected_book(groups, 2 * _BASE_SLIP, tickets),
        },
        "book",
    )
    return {"checked_groups": len(groups), "checked_tickets": tickets, "reconciled": True}
