"""Identical entry tickets with only the terminal index changed. No re-entry after an early exit."""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from math import fsum

import numpy as np

from scripts import spot_swing_ledger as parent
from scripts.spot_model_store import require as check

MINUTE = parent.MINUTE_MS


def tally(rows):
    cash = peak = parent.CAPITAL
    dd = 0.0
    for z, marks in rows:
        check(cash >= z["spent"], "insufficient capital")
        nav = cash + marks
        peaks = np.maximum.accumulate(np.r_[peak, nav])[1:]
        dd = max(dd, float(np.max((peaks - nav) / peaks)))
        peak = float(peaks[-1])
        cash += z["net"]
        check(abs(cash - nav[-1]) < 1e-8, "cash drift")
    book = {k: fsum(z[k] for z, _ in rows) for k in ("net", "gross", "fee", "slip")}
    check(
        abs(book["net"] - book["gross"] + book["fee"] + book["slip"]) < 1e-8
        and abs(cash - parent.CAPITAL - book["net"]) < 1e-8,
        "unreconciled cash flow",
    )
    book.update(
        cash=cash,
        return_pct=100 * book["net"] / parent.CAPITAL,
        drawdown_pct=dd * 100,
        tickets=len(rows),
        wins=sum(z["net"] > 0 for z, _ in rows),
        mean=book["net"] / len(rows) if rows else None,
    )
    return book


def settle(stamps, paths, chosen, slip, durations):
    t, prices, mask, active = parent._validate(stamps, paths, chosen, slip)
    periods = np.asarray(durations)
    check(
        periods.shape == t.shape
        and periods.dtype == np.dtype(np.int64)
        and np.isin(periods, (240, 720)).all(),
        "unexpected duration",
    )
    rows = []
    weeks = defaultdict(list)
    for i in active:
        k = int(np.flatnonzero(mask[i])[0])
        n = int(periods[i])
        decision = int(t[i])
        curve = prices[i, : n + 1, k].astype(np.float64, copy=False)
        entry, exit_price = map(float, (curve[0], curve[-1]))
        units = parent.BUDGET / (1 + parent.FEE) / (1 + parent.BASE_SLIP) / entry
        paid = units * entry * (1 + slip)
        sale = units * exit_price * (1 - slip)
        spent = paid * (1 + parent.FEE)
        marks = units * curve * (1 - slip) * (1 - parent.FEE) - spent
        gross = units * (exit_price - entry)
        fee = (paid + sale) * parent.FEE
        impact = units * (entry + exit_price) * slip
        net = gross - fee - impact
        check(
            np.isfinite(marks).all() and abs(net - float(marks[-1])) < 1e-8,
            "settlement mismatch",
        )
        iso = (parent.UTC_EPOCH + timedelta(milliseconds=decision)).isocalendar()
        week = f"{iso.year:04d}-W{iso.week:02d}"
        weeks[week].append(net)
        z = {
            "time": decision,
            "entry_ms": decision + MINUTE,
            "exit_ms": decision + (n + 1) * MINUTE,
            "index": k,
            "entry": entry,
            "exit": exit_price,
            "units": units,
            "spent": spent,
            "week": week,
            "gross": gross,
            "fee": fee,
            "slip": impact,
            "net": net,
            "hold_minutes": n,
        }
        rows.append((z, marks))
    weekly = {k: fsum(v) for k, v in weeks.items()}
    best = max(sorted(weekly), key=weekly.get, default=None)
    book = tally(rows)
    book.update(
        weekly=weekly,
        best_week=best,
        without_best_week=None,
        excluded_best_week=None,
        without_best_ticket=book["net"] - max(z["net"] for z, _ in rows)
        if rows
        else None,
    )
    if len(weekly) > 1:
        rest = tally([(z, m) for z, m in rows if z["week"] != best])
        book.update(
            without_best_week=rest["net"],
            excluded_best_week={
                "removed_week": best,
                **{k: rest[k] for k in ("net", "tickets", "drawdown_pct")},
            },
        )
    return book, [z for z, _ in rows]


def verify(book, rows, t, reference, chosen, slip, periods):
    """Independent scalar liquidation marks on the second CSV reader's closes."""
    use = np.argwhere(chosen)
    check(book["tickets"] == len(rows) == len(use), "changed entries")
    cash = peak = 400.0
    dd = 0.0
    for z, (i, k) in zip(rows, use, strict=True):
        n = int(periods[i])
        check(
            z["time"] == t[i]
            and z["index"] == k
            and z["entry_ms"] == t[i] + 60000
            and z["exit_ms"] == t[i] + (n + 1) * 60000,
            "entry or exit clock changed",
        )
        curve = reference[i, :, k]
        units = 25.0 / (1.001 * 1.0015 * float(curve[0]))
        spent = units * float(curve[0]) * (1 + slip) * 1.001
        check(
            abs(z["spent"] - spent) < 1e-8
            and abs(z["units"] / units - 1) < 1e-10
            and z["exit"] == curve[n]
            and z["entry"] == curve[0],
            "fills differ",
        )
        for close in curve[: n + 1]:
            proceeds = units * float(close) * 0.999 * (1 - slip)
            nav = cash - spent + proceeds
            peak = max(peak, nav)
            dd = max(dd, 100 * (peak - nav) / peak)
        check(abs(nav - cash - z["net"]) < 1e-8, "scalar mark mismatch")
        cash = nav
    check(
        abs(cash - book["cash"]) < 1e-7 and abs(dd - book["drawdown_pct"]) < 1e-7,
        "independent ledger disagreement",
    )
