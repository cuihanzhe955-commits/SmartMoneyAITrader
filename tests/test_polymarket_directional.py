from decimal import Decimal as D

import pytest

from scripts.research_polymarket_directional import (
    Bar, Policy, fit, ledger, simulate_entry, spot_features, visible, walk,
)


T = 1_800_000_000_000_000
POLICY = Policy(1500, 2000, D(20), D(".07"), 10, D(".03"))


def frame(timestamp, ask, size=25, bid=".40", received=None):
    return {
        "event_us": timestamp, "receive_us": timestamp if received is None else received,
        "valid": True, "asks": [[D(ask)], [D(size)]], "bids": [[D(bid)], [D(40)]],
    }


def test_spot_features_only_read_fully_closed_bars_after_information_lag():
    start = 1_800_000_000
    bars = {t: Bar(80_000 + (t % 25), 1, 0.6) for t in range(start - 350, start + 300)}
    original = spot_features(bars, start, 180, 2)
    for second in range(start + 178, start + 300):
        bars[second] = Bar(1, 100, 0)
    assert spot_features(bars, start, 180, 2) == original
    del bars[start + 177]
    assert spot_features(bars, start, 180, 2) is None


def test_pre_open_features_ignore_entire_contract_window():
    bars = {t: Bar(1 + t % 3, 3, 2) for t in range(-300, -46)}
    before = spot_features(bars, 0, -45, 2)
    bars.update({t: Bar(10, 14, 14) for t in range(-47, 300)})
    assert before is not None
    assert spot_features(bars, 0, -45, 2) == before


def test_cost_and_margin_can_reject_pre_fee_edge_and_charging_depth_only_once():
    assert walk(((D(".50"), D(100)),), D(".54"), POLICY) is None
    data = walk(((D(".50"), D(10)), (D(".51"), D(10))), D(".60"), POLICY)
    assert data["gross"] == D("10.10")
    assert data["book_walk"] == D(".10")
    assert data["fee"] == D(".34993")
    assert data["slippage"] == D(".0101")
    assert data["cost"] == D("10.46003")


@pytest.mark.parametrize("shift", [1, -2_000_001])
def test_neither_future_nor_stale_receipt_is_admissible(shift):
    assert visible(frame(T - 10, ".52", received=T + shift), T, 2000) is None
    assert visible(frame(T + shift, ".52", received=T - 10), T, 2000) is None


def test_simulation_never_chases_price_or_reuses_other_outcome_after_arrival():
    at_arrival = T + 1_500_000
    decision = {"Up": frame(T, ".50"), "Down": frame(T, ".54")}
    books = {"0": decision, "1500": {"Up": frame(at_arrival, ".51"), "Down": frame(at_arrival, ".45")}}
    assert simulate_entry(books, T, .62, POLICY) == (None, "arrival_lost_full_depth_at_limit")
    books["1500"]["Up"] = frame(at_arrival, ".49")
    execution, status = simulate_entry(books, T, .62, POLICY)
    assert status == "full_simulated"
    assert execution["side"] == "Up"
    assert execution["decision_limit"] == D(".50")
    assert execution["frame_receive_us"] == at_arrival
    assert execution["expected_net"] > 20 * POLICY.edge


def test_simulation_disallows_partial_fills_and_crossed_decision_books():
    decision = {"Up": frame(T, ".50"), "Down": frame(T, ".54")}
    books = {"0": decision, "1500": {"Up": frame(T + 1_500_000, ".49", size=10)}}
    assert simulate_entry(books, T, .62, POLICY) == (None, "arrival_lost_full_depth_at_limit")
    decision["Down"] = frame(T, ".44", bid=".44")
    assert simulate_entry(books, T, .62, POLICY) == (None, "unavailable_decision_book")


def test_model_uses_fixed_columns_and_learns_signal_without_quotes():
    samples = [((float(i), float(i % 3)), int(i >= 0)) for i in range(-60, 60)]
    model = fit(samples, (0,))
    assert model.predict((-20, 100)) < 0.5 < model.predict((20, 1))
    assert model.predict((20, 1)) == model.predict((20, 100))


def test_simulated_ledger_uses_settlement_clock_and_tracks_cash_and_attributed_drawdown():
    entries = [
        dict(start=0, arrival_us=1, resolved_us=5, cost=D(10), payout=D(20),
             fee=D(".17"), slippage=D(".01"), book_walk=D(".02"), expected_net=D(1)),
        dict(start=300, arrival_us=2, resolved_us=3, cost=D(12), payout=D(0),
             fee=D(".16"), slippage=D(".02"), book_walk=D(".03"), expected_net=D(1)),
    ]
    row = ledger(entries)
    assert row["net"] == D(-2)
    assert row["settled_drawdown_pct"] == D("1.2")
    assert row["cash_drawdown_pct"] == D("2.2")
    assert row["fee"] == D(".33")
    with pytest.raises(ValueError, match="One simulated entry"):
        ledger([entries[0], entries[0]])

def test_prospective_paper_trade_has_no_payout_until_public_resolution():
    from scripts.observe_polymarket_directional_paper import settlement

    decision = {
        "status": "full_simulated", "slug": "btc-updown-5m-1800000000",
        "paper_fill": {"side": "Up", "levels": [[".50", "20", ".33", ".01"]], "cost": "10.34"},
    }
    market = {
        "slug": decision["slug"], "closed": True, "umaResolutionStatus": "resolved",
        "outcomes": '["Down","Up"]', "outcomePrices": '["0","1"]',
    }
    assert settlement({"status": "spot_unavailable_at_decision"}, {}, T) == {
        "status": "no_paper_position", "decision_status": "spot_unavailable_at_decision",
    }
    assert settlement(decision, market, T + 299_000_000) == {"status": "settlement_pending"}
    result = settlement(decision, market, T + 301_000_000)
    assert result["payout"] == D(20)
    assert result["net"] == D("9.66")
    with pytest.raises(ValueError, match="does not match"):
        settlement(decision, {**market, "slug": "btc-updown-5m-1800000300"}, T + 301_000_000)
