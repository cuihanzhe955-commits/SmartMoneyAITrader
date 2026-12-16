"""Cost diagnostics and best-week sensitivity for the four-hour spot signal books."""

from datetime import UTC, datetime, timedelta
from math import isclose

import numpy as np

from scripts import spot_netprofit_verify as audit
from scripts import spot_shadow_horizon_score as horizon

_LEVELS = {"base": horizon.SLIP, "stress": 2 * horizon.SLIP}
_MINUTE_MS = 60_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_TOLERANCE = 1e-7


def _check_total(actual, expected, field):
    if not isclose(actual, expected, rel_tol=0, abs_tol=_TOLERANCE):
        raise ValueError(f"{field}: {actual!r} differs from {expected!r}")


def _entries(stamps, paths, mask):
    records = []
    weeks = {}
    for index in np.flatnonzero(mask.any(axis=1)):
        entry = _EPOCH + timedelta(milliseconds=int(stamps[index]) + _MINUTE_MS)
        end = entry + timedelta(minutes=240)
        year, week, _ = entry.isocalendar()
        week = f"{year}-W{week:02d}"
        weeks[index] = week
        selected_prices = paths[index][:, mask[index]]
        allocation = np.full(selected_prices.shape[1], horizon.TICKET)
        records.append(
            {
                "when": entry.isoformat(),
                "end": end.isoformat(),
                "week": week,
                "k": len(allocation),
                "ledgers": {
                    "signal": {
                        level: horizon.reprice(selected_prices, allocation, slip)
                        for level, slip in _LEVELS.items()
                    }
                },
            }
        )
    return records, weeks


def metrics(stamps, paths, mask, books):
    """Measure per-ticket cost and re-run the signal books with each winning week removed."""
    audit.verify(stamps, paths, mask, books)

    entry = paths[:, 0][mask]
    exit_ = paths[:, -1][mask]
    # Tickets buy the same base-sized quantity in the stress book.
    quantity = horizon.TICKET / (entry * (1 + horizon.SLIP) * (1 + horizon.FEE))
    gross_by_ticket = (exit_ - entry) * quantity
    gross = float(gross_by_ticket.sum())
    winning_gross = float(gross_by_ticket[gross_by_ticket > 0].sum())

    removed_books = {}
    if len(books["base"]["weekly"]) >= 2:
        records, weeks = _entries(stamps, paths, mask)
        for week in dict.fromkeys(book["best_week"] for book in books.values()):
            retained_records = [row for row in records if row["week"] != week]
            retained_mask = mask.copy()
            retained_mask[[index for index, entry_week in weeks.items() if entry_week == week]] = False
            repriced = {level: horizon.ledger(retained_records, "signal", level) for level in _LEVELS}
            audit.verify(stamps, paths, retained_mask, repriced)
            removed_books[week] = repriced

    result = {}
    for level, slip in _LEVELS.items():
        book = books[level]
        tickets = book["tickets"]
        costs = book["fee"] + book["slip"]
        _check_total(book["gross"], gross, f"{level}.gross")
        net_per_ticket = None
        if tickets:
            fees = ((entry * (1 + slip) + exit_ * (1 - slip)) * quantity) * horizon.FEE
            slippage = (entry + exit_) * quantity * slip
            _check_total(costs / tickets, float((fees + slippage).mean()), f"{level}.cost per ticket")
            _check_total(costs / tickets, (gross - book["net"]) / tickets, f"{level}.cost from net per ticket")
            net_per_ticket = float(book["net"]) / tickets

        week = book["best_week"]
        remaining = None
        if book["without_best_week"] is not None:
            remaining = removed_books[week][level]
            _check_total(remaining["net"], book["without_best_week"], f"{level}.without_best_week")
        result[level] = {
            "net_per_ticket": net_per_ticket,
            "cost_share_pct": float(costs) / gross * 100 if gross > 0 else None,
            "cost_to_wins_pct": float(costs) / winning_gross * 100 if winning_gross > 0 else None,
            "removed_week": week,
            "without_best_week": remaining,
        }
    return result
