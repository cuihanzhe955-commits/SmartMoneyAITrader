from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from scripts import spot_shadow_horizon_score as horizon
from scripts.spot_netprofit_verify import verify


def _market():
    # First decision is in the previous ISO week and year, but entry is Monday.
    first = datetime(2021, 1, 3, 23, 59, tzinfo=UTC)
    second = first + timedelta(days=7)
    stamps = np.array([int(when.timestamp() * 1_000) for when in (first, second)], dtype=np.int64)
    paths = np.full((2, 241, 8), 100.0, dtype=np.float64)
    paths[0, 60, 0] = 60.0
    paths[0, -1, 0] = 120.0
    paths[1, -1, 7] = 90.0
    flags = np.zeros((2, 8), dtype=bool)
    flags[0, 0] = flags[1, 7] = True
    return stamps, paths, flags


def _original_book(stamps, paths, flags):
    records = []
    for stamp, path, mask in zip(stamps, paths, flags, strict=True):
        if not mask.any():
            continue
        entry = datetime.fromtimestamp(int(stamp) / 1_000, tz=UTC) + timedelta(minutes=1)
        end = entry + timedelta(minutes=240)
        year, week, _ = entry.isocalendar()
        records.append(
            {
                "when": entry.isoformat(),
                "end": end.isoformat(),
                "week": f"{year}-W{week:02d}",
                "k": int(mask.sum()),
                "ledgers": {
                    "signal": {
                        level: horizon.reprice(path, 25 * mask, slip)
                        for level, slip in (("base", 0.0015), ("stress", 0.003))
                    }
                },
            }
        )
    return {level: horizon.ledger(records, "signal", level) for level in ("base", "stress")}


def test_reconciles_positive_and_negative_iso_weeks_and_intraperiod_drawdown():
    stamps, paths, flags = _market()
    book = _original_book(stamps, paths, flags)
    base = book["base"]
    qty = 25 / (100 * 1.0015 * 1.001)
    assert base["weekly"] == pytest.approx(
        {"2021-W01": qty * 120 * 0.9985 * 0.999 - 25, "2021-W02": qty * 90 * 0.9985 * 0.999 - 25}
    )
    assert base["best_week"] == "2021-W01"
    assert base["without_best_week"] == pytest.approx(base["weekly"]["2021-W02"])
    assert base["drawdown_pct"] == pytest.approx((25 - qty * 60 * 0.9985 * 0.999) / 4)
    assert book["stress"]["net"] < base["net"]
    assert verify(stamps, paths, flags, book) == {"checked_groups": 2, "checked_tickets": 2, "reconciled": True}


def test_reconciles_no_signal_and_checks_null_totals():
    stamps, paths, flags = _market()
    flags[:] = False
    book = _original_book(stamps, paths, flags)
    assert verify(stamps, paths, flags, book) == {"checked_groups": 0, "checked_tickets": 0, "reconciled": True}
    for level in ("base", "stress"):
        for field in ("net", "return_pct", "drawdown_pct", "best_week", "without_best_week"):
            assert book[level][field] is None
    book["base"]["net"] = 0.0
    with pytest.raises(ValueError, match=r"book\.base\.net"):
        verify(stamps, paths, flags, book)


@pytest.mark.parametrize("field,value", [("fee", float("nan")), ("net", 100.0), ("drawdown_pct", 0.0)])
def test_rejects_wrong_numeric_totals(field, value):
    stamps, paths, flags = _market()
    book = _original_book(stamps, paths, flags)
    book["stress"][field] = value
    with pytest.raises(ValueError, match=rf"book\.stress\.{field}"):
        verify(stamps, paths, flags, book)


def test_rejects_overlapping_timestamps_even_without_signals():
    stamps, paths, flags = _market()
    flags[:] = False
    book = _original_book(stamps, paths, flags)
    stamps[1] = stamps[0] + 240 * 60_000
    assert verify(stamps, paths, flags, book)["reconciled"]
    stamps[1] -= 1
    with pytest.raises(ValueError, match="overlapping"):
        verify(stamps, paths, flags, book)
