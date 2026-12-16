"""Pure synthetic data for paired cash-flow and stress-clock validation."""

from copy import deepcopy
from datetime import UTC, datetime

import pytest

from scripts import spot_stress_readout as reader


def sample():
    t = int(datetime(2026, 1, 5, tzinfo=UTC).timestamp() * 1000)
    books = {}
    rows = {}
    for level, slip in reader.LEVELS.items():
        rows[level] = []
        for i, end in enumerate((107.0, 102.0)):
            stamp = t + i * 7 * 86_400_000
            units = 25 / (100 * 1.0015 * 1.001)
            paid = units * 100 * (1 + slip)
            sale = units * end * (1 - slip)
            rows[level].append(
                {
                    "time": stamp,
                    "entry_ms": stamp + 60000,
                    "exit_ms": stamp + 721 * 60000,
                    "index": 0,
                    "asset": "XUSDT",
                    "week": f"2026-W0{i + 2}",
                    "entry": 100.0,
                    "exit": end,
                    "units": units,
                    "spent": paid * 1.001,
                    "gross": units * (end - 100),
                    "fee": (paid + sale) * 0.001,
                    "slip": (100 + end) * units * slip,
                    "net": sale * 0.999 - paid * 1.001,
                }
            )
        weekly = {a["week"]: a["net"] for a in rows[level]}
        totals = {
            key: sum(a[key] for a in rows[level])
            for key in ["net", "gross", "fee", "slip"]
        }
        # The first asset halves intratrade, then closes above the entry.
        draw = (rows[level][0]["spent"] - units * 50 * (1 - slip) * 0.999) / 4
        books[level] = {
            **totals,
            "weekly": weekly,
            "tickets": 2,
            "wins": 2,
            "drawdown_pct": draw,
            "cash": 400 + totals["net"],
            "best_week": "2026-W02",
            "without_best_week": weekly["2026-W03"],
        }

    def prices(symbol, when):
        assert symbol == "XUSDT"
        end = 107.0 if when == t else 102.0
        return [100.0, 50.0 if when == t else 100.0] + [100.0] * 718 + [end]

    return books, rows, prices


def test_pair_excludes_original_winner_and_revalues_intratrade_risk():
    books, rows, prices = sample()
    summary = reader.verify_pair(books, rows, prices)
    assert summary["base"]["drawdown_pct"] > 3
    assert summary["stress_same_week_drawdown_pct"] < 0.1
    assert summary["exclusions"]["robust"]
    assert summary["exclusions"]["same_week_ex"] == pytest.approx(
        rows["stress"][1]["net"]
    )


@pytest.mark.parametrize(
    "key",
    [
        "units",
        "time",
        "entry",
        "week",
        "fee",
        "net",
        "exit_ms",
        "spent",
        "gross",
        "slip",
    ],
)
def test_changed_stress_ticket_cannot_pass(key):
    b, r, prices = sample()
    r["stress"][1][key] = "2026-W09" if key == "week" else r["stress"][1][key] + 1
    with pytest.raises(ValueError):
        reader.verify_pair(b, r, prices)


def test_exclusion_requires_two_weeks_and_correct_drawdown():
    b, r, prices = sample()
    b["stress"]["drawdown_pct"] = 0
    with pytest.raises(ValueError):
        reader.verify_pair(b, r, prices)
    b, r, prices = sample()
    r["stress"] = []
    with pytest.raises(ValueError):
        reader.verify_pair(b, r, prices)


def test_minute_gap_or_duplicate_entry_is_rejected():
    b, r, prices = sample()
    with pytest.raises(ValueError):
        reader.verify_pair(b, r, lambda sym, t: prices(sym, t)[:-1])
    d = deepcopy(r)
    for tickets in d.values():
        tickets.insert(0, tickets[0].copy())
    with pytest.raises(ValueError):
        reader.verify_pair(b, d, prices)
