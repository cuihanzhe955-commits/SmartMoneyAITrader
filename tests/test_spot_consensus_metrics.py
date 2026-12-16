import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from scripts import spot_shadow_horizon_score as horizon
from scripts.spot_consensus_metrics import metrics


def _market(*weekly_exits):
    first_decision = datetime(2021, 1, 3, 23, 59, tzinfo=UTC)
    starts = [first_decision + timedelta(weeks=i) for i in range(len(weekly_exits))]
    stamps = np.array([int(when.timestamp() * 1_000) for when in starts], dtype=np.int64)
    paths = np.full((len(starts), 241, 8), 100.0, dtype=np.float64)
    mask = np.zeros((len(starts), 8), dtype=bool)
    for index, exits in enumerate(weekly_exits):
        mask[index, : len(exits)] = True
        paths[index, -1, : len(exits)] = exits
    return stamps, paths, mask


def _books(stamps, paths, mask):
    records = []
    for stamp, path, selected in zip(stamps, paths, mask, strict=True):
        if not selected.any():
            continue
        entry = datetime.fromtimestamp((int(stamp) + 60_000) / 1_000, UTC)
        year, week, _ = entry.isocalendar()
        records.append(
            {
                "when": entry.isoformat(),
                "end": (entry + timedelta(hours=4)).isoformat(),
                "week": f"{year}-W{week:02d}",
                "k": int(selected.sum()),
                "ledgers": {
                    "signal": {
                        "base": horizon.reprice(path, 25 * selected, 0.0015),
                        "stress": horizon.reprice(path, 25 * selected, 0.003),
                    }
                },
            }
        )
    return {level: horizon.ledger(records, "signal", level) for level in ("base", "stress")}


def test_reprices_each_levels_best_utc_entry_week_with_fixed_quantities():
    market = _market((103.5,), (102.1, 102.1))
    market[1][0, 60, 0] = 60.0
    books = _books(*market)
    result = metrics(*market, books)
    qty = 25 / (100 * 1.0015 * 1.001)
    for level, removed_week, retained_assets, retained_exit, slip in (
        ("base", "2021-W02", 1, 103.5, 0.0015),
        ("stress", "2021-W01", 2, 102.1, 0.003),
    ):
        book = result[level]
        assert book["removed_week"] == removed_week
        remaining = book["without_best_week"]
        assert remaining["tickets"] == retained_assets
        assert remaining["groups"] == 1
        assert removed_week not in remaining["weekly"]
        assert remaining["net"] == pytest.approx(
            retained_assets * qty * (retained_exit * (1 - slip) * 0.999 - 100 * (1 + slip) * 1.001)
        )
        assert remaining["net"] == pytest.approx(books[level]["without_best_week"])
        gross = qty * (3.5 + 2 * 2.1)
        costs = books[level]["fee"] + books[level]["slip"]
        assert book["cost_share_pct"] == pytest.approx(100 * costs / gross)
        assert book["cost_to_wins_pct"] == pytest.approx(book["cost_share_pct"])
        assert book["net_per_ticket"] == pytest.approx(books[level]["net"] / 3)
    assert result["base"]["without_best_week"]["drawdown_pct"] == pytest.approx(
        (25 - qty * 60 * 0.9985 * 0.999) / 4
    )
    assert result["stress"]["without_best_week"]["drawdown_pct"] < 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("exits", [(), ((),)])
def test_no_tickets_produce_no_ratios_or_week(exits):
    market = _market(*exits)
    result = metrics(*market, _books(*market))
    for values in result.values():
        assert all(value is None for value in values.values())


@pytest.mark.parametrize("weekly_exits, has_gross_winner", [((103, 95), True), ((100, 95), False)])
def test_single_active_week_and_nonpositive_gross(weekly_exits, has_gross_winner):
    market = _market(weekly_exits, ())
    books = _books(*market)
    result = metrics(*market, books)
    for level, values in result.items():
        assert values["removed_week"] == "2021-W01"
        assert values["without_best_week"] is None
        assert values["cost_share_pct"] is None
        assert values["net_per_ticket"] == pytest.approx(books[level]["net"] / 2)
        if has_gross_winner:
            costs = books[level]["fee"] + books[level]["slip"]
            winner = 25 * 3 / (100 * 1.0015 * 1.001)
            assert values["cost_to_wins_pct"] == pytest.approx(100 * costs / winner)
        else:
            assert values["cost_to_wins_pct"] is None


def test_rejects_wrong_stress_gross():
    market = _market((103.5,), (102.1, 102.1))
    books = _books(*market)
    books["stress"]["gross"] += 0.01
    with pytest.raises(ValueError, match=r"book\.stress\.gross"):
        metrics(*market, books)
