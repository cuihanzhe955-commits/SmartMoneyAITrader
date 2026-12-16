from datetime import UTC, datetime

import numpy as np
import pytest

from scripts import spot_exitguard_ledger as exitguard
from scripts import spot_swing_ledger as swing

MONDAY_MS = int(datetime(2025, 1, 6, tzinfo=UTC).timestamp() * 1000)
WEEK_MS = 7 * 24 * 60 * swing.MINUTE_MS


def panel(offsets_ms):
    stamps = MONDAY_MS + np.array(offsets_ms, dtype=np.int64)
    paths = np.full((len(stamps), 721, 8), 100.0)
    chosen = np.zeros((len(stamps), 8), dtype=bool)
    chosen[:, 0] = True
    return stamps, paths, chosen


def assert_ledger_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, dict):
            assert_ledger_equal(actual[key], value)
        elif isinstance(value, float):
            assert actual[key] == pytest.approx(value)
        else:
            assert actual[key] == value


@pytest.mark.parametrize("slip", [swing.BASE_SLIP, swing.STRESS_SLIP])
def test_full_hold_matches_existing_ledger(slip):
    stamps, paths, chosen = panel([0, 720 * swing.MINUTE_MS, WEEK_MS])
    chosen[1, 0] = False
    paths[0, 500, 0] = 71.0
    paths[0, -1, 0] = 125.0
    paths[2, -1, 0] = 90.0
    durations = np.full(len(stamps), 720, dtype=np.int64)

    reference, old_records = swing.settle(stamps, paths, chosen, slip)
    book, records = exitguard.settle(stamps, paths, chosen, slip, durations)

    assert_ledger_equal(book, reference)
    assert len(records) == len(old_records)
    for record, old_record in zip(records, old_records, strict=True):
        assert_ledger_equal(record, {**old_record, "hold_minutes": 720})


def test_early_exit_ignores_later_prices_and_marks_liquidation_drawdown():
    stamps, paths, chosen = panel([0])
    paths[0, 60, 0] = 120.0
    paths[0, 180, 0] = 80.0
    paths[0, 240, 0] = 110.0
    durations = np.array([240], dtype=np.int64)
    slip = swing.STRESS_SLIP
    paths[0, 241:, 0] = 1.0
    book, records = exitguard.settle(stamps, paths, chosen, slip, durations)
    paths[0, 241:, 0] = 1e6
    assert exitguard.settle(stamps, paths, chosen, slip, durations) == (book, records)

    (record,) = records
    _, (full_record,) = swing.settle(stamps, paths, chosen, slip)
    assert record["entry_ms"] == full_record["entry_ms"] == stamps[0] + swing.MINUTE_MS
    assert record["spent"] == pytest.approx(full_record["spent"])
    assert record["units"] == pytest.approx(full_record["units"])
    assert record["hold_minutes"] == 240
    assert record["exit_ms"] == stamps[0] + 241 * swing.MINUTE_MS
    assert record["exit"] == 110.0

    units = swing.BUDGET / (1 + swing.FEE) / (1 + swing.BASE_SLIP) / 100
    spent = units * 100 * (1 + slip) * (1 + swing.FEE)
    liquidation_factor = units * (1 - slip) * (1 - swing.FEE)
    peak = swing.CAPITAL - spent + 120 * liquidation_factor
    trough = swing.CAPITAL - spent + 80 * liquidation_factor
    expected_net = 110 * liquidation_factor - spent
    assert book["net"] == pytest.approx(expected_net)
    assert record["net"] == pytest.approx(expected_net)
    assert book["drawdown_pct"] == pytest.approx(100 * (peak - trough) / peak)


def test_weekly_exclusion_recomputes_remaining_path():
    stamps, paths, chosen = panel([0, WEEK_MS])
    paths[0, 100, 0] = 300.0
    paths[0, 240, 0] = 150.0
    paths[0, 241:, 0] = 10.0
    paths[1, 100, 0] = 80.0
    durations = np.array([240, 720], dtype=np.int64)
    slip = swing.BASE_SLIP

    book, _ = exitguard.settle(stamps, paths, chosen, slip, durations)
    retained, _ = exitguard.settle(
        stamps[1:], paths[1:], chosen[1:], slip, durations[1:]
    )

    assert book["best_week"] == "2025-W02"
    assert book["without_best_week"] == pytest.approx(retained["net"])
    assert_ledger_equal(
        book["excluded_best_week"],
        {
            "removed_week": "2025-W02",
            "net": retained["net"],
            "drawdown_pct": retained["drawdown_pct"],
            "tickets": 1,
        },
    )
    assert retained["drawdown_pct"] < book["drawdown_pct"]


@pytest.mark.parametrize("active", [False, True])
def test_zero_or_one_active_week_has_no_week_exclusion(active):
    stamps, paths, chosen = panel([0])
    chosen[0, 0] = active
    book, records = exitguard.settle(
        stamps, paths, chosen, swing.BASE_SLIP, np.array([240], dtype=np.int64)
    )
    assert len(records) == book["tickets"] == int(active)
    assert len(book["weekly"]) == int(active)
    assert book["best_week"] == ("2025-W02" if active else None)
    assert book["without_best_week"] is None
    assert book["excluded_best_week"] is None
    if not active:
        assert book["cash"] == swing.CAPITAL
        assert book["drawdown_pct"] == book["net"] == 0
        assert book["mean"] is None


@pytest.mark.parametrize(
    "durations",
    [
        np.array([240.0, 720.0]),
        np.array([240, 720], dtype=np.int32),
        np.array([240], dtype=np.int64),
        np.array([[240, 720]], dtype=np.int64),
        np.array([240, 241], dtype=np.int64),
    ],
)
def test_invalid_duration_rejected_even_for_cash_rows(durations):
    stamps, paths, chosen = panel([0, WEEK_MS])
    chosen[1, 0] = False
    with pytest.raises(ValueError):
        exitguard.settle(stamps, paths, chosen, swing.BASE_SLIP, durations)


def test_overlapping_entry_slots_rejected_even_after_early_exit():
    stamps, paths, chosen = panel([0, 480 * swing.MINUTE_MS])
    durations = np.full(len(stamps), 240, dtype=np.int64)
    with pytest.raises(ValueError):
        exitguard.settle(stamps, paths, chosen, swing.BASE_SLIP, durations)
