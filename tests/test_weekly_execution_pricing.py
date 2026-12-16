"""USDT flow and time-boundary checks on deterministic synthetic fills only."""
import pytest

from scripts.check_weekly_execution import price_row, sensitivity, summary
from scripts.research_weekly_spot import Bar
from datetime import date


def order(q, day="2020-01-02", price=100.):
    return {"day":day, "symbol":"BTCUSDT", "units":q, "reference":price}


def bars():
    return [dict(high=102., low=98., base=1000., quote=101000.)] + [
        dict(high=103., low=97., base=2000., quote=198000.) for _ in range(4)]


@pytest.mark.parametrize("q", [2., -2.])
def test_direction_and_volume_weighted_pricing(q):
    r = price_row(order(q), bars(), "five", .0015)
    assert r["vwap"] == pytest.approx(893000/9000)
    assert r["drift_cost"] == pytest.approx(q*(893000/9000-100))
    assert r["residual_cost"] == pytest.approx(2*.0015*893000/9000)
    assert r["fee"] == pytest.approx(2*r["price"]*.001)
    assert r["too_large"] is False
    one = price_row(order(q), bars(), "minute", .0015)
    assert one["drift_bps"] == pytest.approx(100 if q > 0 else -100)
    assert one["too_large"] is True


def test_extreme_not_double_counted_and_reject_incomplete_interval():
    for q, expected in [(1., 103.), (-1., 97.)]:
        r = price_row(order(q), bars(), "extreme", .0015)
        assert r["price"] == expected and r["residual_cost"] == 0
    with pytest.raises(ValueError):
        price_row(order(1), bars()[:-1], "minute", .0015)


def test_fixed_inventory_and_capacity_fail_closed():
    days = ["2020-01-02", "2020-01-03"]
    market = {("BTCUSDT", d): {"minutes":bars()} for d in days}
    tape = {"BTCUSDT":{date.fromisoformat(d):Bar(103, 97, 100, 1e8, 1000) for d in days}}
    original = {"equity":[{"day":d} for d in days], "ledger":[order(2.), order(-2., days[1])],
                "gross_usdt":0., "net_usdt":-1.}
    r = sensitivity(original, tape, market, "minute", "stress")
    assert r["price_only_net"] == pytest.approx(-4*101*(.0015+.001))
    assert r["capacity_failures"] == 2
    assert r["orders"][-1]["illustrative_cash"] == pytest.approx(10000+r["price_only_net"])
    rejected = summary([r]*10, "stress")
    assert rejected["conditional_net_if_capacity_ok"] is None and not rejected["diagnostic_ok"]
    original["ledger"].pop()
    with pytest.raises(ValueError, match="inventory"):
        sensitivity(original, tape, market, "minute", "stress")
