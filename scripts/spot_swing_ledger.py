"""Account-free 12-hour spot marks from a frozen minute-price panel."""

from datetime import UTC, datetime, timedelta
from math import fsum, isclose

import numpy as np

MINUTE_MS = 60_000
GRID_MINUTES = 240
HOLD_MINUTES = 720
CAPITAL = 400.0
BUDGET = 25.0
FEE = 0.001
BASE_SLIP = 0.0015
STRESS_SLIP = 0.003
TARGETS = (0, 1, 3, 5, 6, 7)
UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
LAST_DECISION_MS = 253_402_300_799_999 - (HOLD_MINUTES + 1) * MINUTE_MS


def _validate(stamps, paths, chosen, slip):
    stamps, paths, chosen = map(np.asarray, (stamps, paths, chosen))
    if (
        stamps.ndim != 1
        or stamps.dtype.kind not in "iu"
        or (stamps < 0).any()
        or (stamps > LAST_DECISION_MS).any()
        or (stamps % MINUTE_MS != 0).any()
    ):
        raise ValueError(
            "expected whole-minute UTC decision timestamps in milliseconds"
        )
    stamps = stamps.astype(np.int64, copy=False)
    if (np.diff(stamps) < GRID_MINUTES * MINUTE_MS).any():
        raise ValueError("decision timestamps must increase by at least four hours")
    if (
        paths.shape != (len(stamps), HOLD_MINUTES + 1, 8)
        or paths.dtype.kind not in "fiu"
    ):
        raise ValueError(
            "expected 721 minute prices for each of eight series per decision"
        )
    if not np.isfinite(paths).all() or (paths <= 0).any():
        raise ValueError("prices must be finite and positive")
    if (
        chosen.shape != (len(stamps), 8)
        or chosen.dtype != bool
        or chosen[:, [2, 4]].any()
        or (chosen.sum(axis=1) > 1).any()
    ):
        raise ValueError("expected at most one selected target per decision")
    if slip not in (BASE_SLIP, STRESS_SLIP):
        raise ValueError("expected base or stress slippage")
    active = np.flatnonzero(chosen.any(axis=1))
    if (np.diff(stamps[active]) < HOLD_MINUTES * MINUTE_MS).any():
        raise ValueError("selected holdings overlap")
    return stamps, paths, chosen, active


def _run(stamps, paths, chosen, active, slip, matched):
    cash = peak = CAPITAL
    drawdown = 0.0
    records = []
    for row in active:
        decision = int(stamps[row])
        index = int(np.flatnonzero(chosen[row])[0])
        columns = TARGETS if matched else (index,)
        path = paths[row][:, columns].astype(np.float64, copy=False)
        entry, exit_price = path[0], path[-1]
        units = (BUDGET / len(columns) / (1 + FEE) / (1 + BASE_SLIP)) / entry

        buy = (1 + slip) * units * entry
        sale = (1 - slip) * (path * units)
        spent = float(buy.sum() * (1 + FEE))
        if spent > cash + 1e-8:
            raise ValueError("insufficient simulated cash for scheduled entry")
        delta = sale.sum(axis=1) * (1 - FEE) - spent
        gross = float(((exit_price - entry) * units).sum())
        fee = float(FEE * (buy.sum() + sale[-1].sum()))
        slippage = float((slip * (exit_price * units + entry * units)).sum())
        net = gross - fee - slippage
        if not np.isfinite(delta).all() or not isclose(
            net, float(delta[-1]), rel_tol=1e-12, abs_tol=1e-8
        ):
            raise ValueError("position cash flows do not reconcile")

        marks = cash + delta
        peaks = np.maximum.accumulate(np.r_[peak, marks])[1:]
        drawdown = max(drawdown, float(np.max((peaks - marks) / peaks)))
        cash = float(marks[-1])
        peak = float(peaks[-1])

        iso = (UTC_EPOCH + timedelta(milliseconds=decision)).isocalendar()
        record = {
            "time": decision,
            "entry_ms": decision + MINUTE_MS,
            "exit_ms": decision + (HOLD_MINUTES + 1) * MINUTE_MS,
            "gross": gross,
            "fee": fee,
            "slip": slippage,
            "net": net,
            "week": f"{iso.year:04d}-W{iso.week:02d}",
        }
        if not matched:
            record.update(
                index=index,
                entry=float(entry[0]),
                exit=float(exit_price[0]),
                units=float(units[0]),
                spent=spent,
            )
        records.append(record)

    net = fsum(record["net"] for record in records)
    gross = fsum(record["gross"] for record in records)
    fee = fsum(record["fee"] for record in records)
    slippage = fsum(record["slip"] for record in records)
    if not isclose(net, cash - CAPITAL, rel_tol=1e-12, abs_tol=1e-7) or not isclose(
        net, gross - fee - slippage, rel_tol=1e-12, abs_tol=1e-7
    ):
        raise ValueError("book cash flows do not reconcile")
    return {
        "cash": cash,
        "net": net,
        "gross": gross,
        "fee": fee,
        "slip": slippage,
        "return_pct": 100 * net / CAPITAL,
        "drawdown_pct": 100 * drawdown,
        "tickets": len(records),
        "wins": sum(record["net"] > 0 for record in records),
        "mean": net / len(records) if records else None,
    }, records


def _ledger(stamps, paths, chosen, slip, *, matched):
    stamps, paths, chosen, active = _validate(stamps, paths, chosen, slip)
    slip = float(slip)
    book, records = _run(stamps, paths, chosen, active, slip, matched)

    by_week = {}
    for record in records:
        by_week.setdefault(record["week"], []).append(record["net"])
    weekly = {week: fsum(values) for week, values in by_week.items()}
    best_week = max(sorted(weekly), key=weekly.__getitem__, default=None)
    best_ticket = max((record["net"] for record in records), default=None)
    book.update(
        weekly=weekly,
        best_week=best_week,
        without_best_week=None,
        excluded_best_week=None,
        without_best_ticket=book["net"] - best_ticket
        if best_ticket is not None
        else None,
    )
    if len(weekly) > 1:
        retained = active[np.array([record["week"] != best_week for record in records])]
        excluded, _ = _run(stamps, paths, chosen, retained, slip, matched)
        book["without_best_week"] = excluded["net"]
        book["excluded_best_week"] = {
            "removed_week": best_week,
            "net": excluded["net"],
            "drawdown_pct": excluded["drawdown_pct"],
            "tickets": excluded["tickets"],
        }
    return book, records


def settle(stamps, paths, chosen, slip):
    """Return a single-target book and the corresponding JSON-ready tickets."""
    return _ledger(stamps, paths, chosen, slip, matched=False)


def basket(stamps, paths, chosen, slip):
    """Return the equal-weight six-target book on the same active clock."""
    book, _ = _ledger(stamps, paths, chosen, slip, matched=True)
    return book
