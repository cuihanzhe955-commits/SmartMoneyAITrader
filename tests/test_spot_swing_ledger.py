"""Synthetic checks for the 12-hour spot book and its matched control."""

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from scripts.spot_swing_ledger import BASE_SLIP, STRESS_SLIP, basket, settle

MINUTE = 60_000
HOUR = 60 * MINUTE
MONDAY = int(datetime(2026, 1, 5, tzinfo=UTC).timestamp() * 1000)


def _panel(offset_hours):
    clock = MONDAY + HOUR * np.asarray(offset_hours, dtype=np.int64)
    paths = np.full((len(clock), 721, 8), 100.0)
    chosen = np.zeros((len(clock), 8), dtype=bool)
    return clock, paths, chosen


def test_round_trip_fees_stress_and_intratrade_drawdown():
    clock, paths, chosen = _panel([0])
    paths[0, 400, 1] = 80
    paths[0, -1, 1] = 110
    chosen[0, 1] = True
    units = 25 / (1.001 * 1.0015 * 100)

    books = []
    for slip in (BASE_SLIP, STRESS_SLIP):
        book, (ticket,) = settle(clock, paths, chosen, slip)
        buy = units * 100 * (1 + slip)
        sale = units * 110 * (1 - slip)
        trough_sale = units * 80 * (1 - slip) * 0.999
        assert ticket["time"] == MONDAY
        assert ticket["entry_ms"] == MONDAY + MINUTE
        assert ticket["exit_ms"] == MONDAY + 721 * MINUTE
        assert ticket["index"] == 1
        assert (ticket["entry"], ticket["exit"]) == (100, 110)
        assert ticket["units"] == pytest.approx(units)
        assert ticket["spent"] == pytest.approx(buy * 1.001)
        assert ticket["gross"] == pytest.approx(10 * units)
        assert ticket["fee"] == pytest.approx(0.001 * (buy + sale))
        assert ticket["slip"] == pytest.approx(210 * units * slip)
        assert ticket["net"] == pytest.approx(sale * 0.999 - buy * 1.001)
        assert book["cash"] == pytest.approx(400 + ticket["net"])
        assert book["net"] == pytest.approx(book["gross"] - book["fee"] - book["slip"])
        assert book["return_pct"] == pytest.approx(ticket["net"] / 4)
        assert book["drawdown_pct"] == pytest.approx((buy * 1.001 - trough_sale) / 4)
        assert book["tickets"] == book["wins"] == 1
        assert book["mean"] == ticket["net"]
        assert book["without_best_ticket"] == 0
        assert book["without_best_week"] is book["excluded_best_week"] is None
        json.dumps((book, ticket), allow_nan=False)
        books.append(book)
    assert books[0]["gross"] == books[1]["gross"]
    assert books[0]["net"] > books[1]["net"]


def test_initial_nav_and_both_round_trip_costs_are_in_drawdown():
    clock, paths, chosen = _panel([0])
    chosen[0, 0] = True
    book, (ticket,) = settle(clock, paths, chosen, BASE_SLIP)
    assert ticket["spent"] == pytest.approx(25)
    assert ticket["net"] < 0
    assert book["drawdown_pct"] == pytest.approx(-ticket["net"] / 4)


def test_shared_exit_and_entry_minute_is_allowed():
    clock, paths, chosen = _panel([0, 4, 12])
    chosen[[0, 2], 3] = True
    book, (first, second) = settle(clock, paths, chosen, BASE_SLIP)
    assert first["exit_ms"] == second["entry_ms"]
    assert book["tickets"] == 2
    assert book["drawdown_pct"] == pytest.approx(-book["net"] / 4)


@pytest.mark.parametrize("offset_hours", [[0, 0], [4, 0], [0, 3]])
def test_invalid_decision_order_and_spacing(offset_hours):
    clock, paths, chosen = _panel(offset_hours)
    with pytest.raises(ValueError, match="at least four hours"):
        settle(clock, paths, chosen, BASE_SLIP)


def test_rejects_non_integer_or_non_minute_clock():
    clock, paths, chosen = _panel([0])
    for invalid in (clock.astype(float), clock + 1):
        with pytest.raises(ValueError, match="whole-minute"):
            settle(invalid, paths, chosen, BASE_SLIP)


def test_overlapping_holdings_rejected_in_both_arms():
    clock, paths, chosen = _panel([0, 8])
    chosen[0, 0] = chosen[1, 1] = True
    for run in (settle, basket):
        with pytest.raises(ValueError, match="overlap"):
            run(clock, paths, chosen, BASE_SLIP)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_minute_rejected_even_off_the_selected_path(bad):
    clock, paths, chosen = _panel([0])
    chosen[0, 0] = True
    paths[0, 42, 4] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        settle(clock, paths, chosen, BASE_SLIP)


def test_missing_prices_and_other_slippage_rejected():
    clock, paths, chosen = _panel([0])
    with pytest.raises(ValueError, match="721 minute prices"):
        settle(clock, paths[:, :-1], chosen, BASE_SLIP)
    with pytest.raises(ValueError, match="slippage"):
        settle(clock, paths, chosen, 0.002)


@pytest.mark.parametrize("indices", [(2,), (4,), (0, 1)])
def test_context_assets_and_multiple_selections_rejected(indices):
    clock, paths, chosen = _panel([0])
    chosen[0, indices] = True
    with pytest.raises(ValueError, match="one selected target"):
        settle(clock, paths, chosen, BASE_SLIP)
    with pytest.raises(ValueError, match="one selected target"):
        settle(clock, paths, np.zeros_like(chosen, dtype=int), BASE_SLIP)


def test_week_exclusion_uses_decision_time_and_does_not_backfill():
    clock = np.array(
        [MONDAY - MINUTE, MONDAY + 4 * HOUR, MONDAY + 12 * HOUR, MONDAY + 168 * HOUR]
    )
    paths = np.full((len(clock), 721, 8), 100.0)
    paths[:, -1, 0] = [120, 200, 120, 90]
    paths[3, 350, 0] = 50
    chosen = np.zeros((len(clock), 8), dtype=bool)
    chosen[[0, 2, 3], 0] = True

    book, tickets = settle(clock, paths, chosen, BASE_SLIP)
    first, second, third = tickets
    assert first["entry_ms"] == MONDAY
    assert [item["week"] for item in tickets] == ["2026-W01", "2026-W02", "2026-W03"]
    assert book["weekly"] == {item["week"]: item["net"] for item in tickets}
    assert book["weekly"]["2026-W01"] == book["weekly"]["2026-W02"]
    assert book["best_week"] == "2026-W01"

    retained = chosen.copy()
    retained[0] = False
    reference, retained_tickets = settle(clock, paths, retained, BASE_SLIP)
    assert retained_tickets == [second, third]
    assert book["excluded_best_week"] == {
        "removed_week": "2026-W01",
        "net": reference["net"],
        "drawdown_pct": reference["drawdown_pct"],
        "tickets": 2,
    }
    assert book["without_best_week"] == pytest.approx(second["net"] + third["net"])
    assert book["without_best_ticket"] == pytest.approx(second["net"] + third["net"])


@pytest.mark.parametrize("offset_hours", [[], [0, 4]])
def test_cash_only(offset_hours):
    clock, paths, chosen = _panel(offset_hours)
    book, tickets = settle(clock, paths, chosen, BASE_SLIP)
    assert tickets == []
    assert book == basket(clock, paths, chosen, BASE_SLIP)
    assert book["cash"] == 400
    assert book["weekly"] == {}
    assert all(
        book[key] == 0 for key in ("gross", "net", "fee", "slip", "tickets", "wins")
    )
    assert book["drawdown_pct"] == book["return_pct"] == 0
    assert all(
        book[key] is None
        for key in (
            "mean",
            "best_week",
            "without_best_week",
            "excluded_best_week",
            "without_best_ticket",
        )
    )


def test_matched_basket_uses_six_targets_at_the_same_active_time_only():
    clock, paths, chosen = _panel([0, 4])
    chosen[1, 7] = True
    paths[0, -1, :] = 200
    paths[1, 400, 0] = 40
    paths[1, -1, :] = [80, 90, 500, 110, 500, 100, 120, 130]
    kept_exits = 80 + 90 + 110 + 100 + 120 + 130
    units_per_target = 25 / (6 * 1.001 * 1.0015 * 100)

    for slip in (BASE_SLIP, STRESS_SLIP):
        book = basket(clock, paths, chosen, slip)
        signal, _ = settle(clock, paths, chosen, slip)
        buy = 600 * units_per_target * (1 + slip)
        sale = kept_exits * units_per_target * (1 - slip)
        marked_sale = 540 * units_per_target * (1 - slip)
        assert book["tickets"] == signal["tickets"] == 1
        assert book["gross"] == pytest.approx((kept_exits - 600) * units_per_target)
        assert book["net"] == pytest.approx(sale * 0.999 - buy * 1.001)
        assert book["drawdown_pct"] == pytest.approx(
            (buy * 1.001 - marked_sale * 0.999) / 4
        )
        assert book["fee"] == pytest.approx(0.001 * (buy + sale))
        assert book["slip"] == pytest.approx(
            (600 + kept_exits) * units_per_target * slip
        )
