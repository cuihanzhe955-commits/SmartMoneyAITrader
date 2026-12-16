import copy

import pytest

from scripts import research_meme_holdouts as holdout
from scripts import research_meme_modes as baseline


def test_missing_funding_between_events_and_at_month_end_is_not_filled():
    hour = holdout.HOUR_MS
    events = [(8 * hour + 91, 8, .001), (24 * hour - 1, 8, -.002)]
    assert holdout.funding_coverage(events, 0, 32 * baseline.HOUR) == [16 * hour, 32 * hour]
    assert holdout.funding_coverage(events, 0, 31 * baseline.HOUR) == [16 * hour]


def test_archive_funding_clock_uses_published_schedule_and_keeps_jitter_distinct():
    hour = holdout.HOUR_MS
    events = [(4 * hour - 1, 4, .001), (8 * hour + 902, 4, -.002),
              (12 * hour + 37, 4, .0001)]
    assert holdout.funding_coverage(events, 0, 13 * baseline.HOUR) == []
    with pytest.raises(ValueError, match="collide"):
        holdout.funding_coverage(events + [(4 * hour + 10, 4, .002)], 0, 13 * baseline.HOUR)


def test_liquidity_is_quote_turnover_without_a_contract_multiplier():
    row = [0, 1, 2, .5, 1, 200, 3600000 - 1, "583.02", "6"]
    assert holdout.trade_volume(row) == holdout.TradeVolume(583.02, 6)
    row[7] = "NaN"
    with pytest.raises(ValueError, match="Invalid historical quote volume"):
        holdout.trade_volume(row)


def hedge_audit_fixture():
    start = 48 * baseline.HOUR
    close = start + baseline.HOUR
    spot = {start: (1., 1., 1.), close: (1.25, 1.25, 1.25)}
    perp = {start: (1., 1., 1.), close: (1.20, 1.20, 1.20)}
    funding_ms = close * 1000
    market = baseline.Market({"spot": spot, "perp": perp, "mark": perp},
                             ((funding_ms, funding_ms + 10, .001),))
    ledger = baseline.Ledger(1000., {"spot": .001, "perp": .0006}, .0005)
    ledger.order(market, "BONK", start, "spot_perp_hedge", 1, 100., "fixture")
    ledger.apply_funding(market, "BONK", funding_ms, funding_ms + 10, .001)
    ledger.order(market, "BONK", close, "spot_perp_hedge", 0, 0., "fixture")
    volumes = {("BONK", kind, t): holdout.TradeVolume(50000., 500)
               for kind in ("spot", "perp") for t in range(start - 24 * baseline.HOUR, close + 1, baseline.HOUR)}
    plan = {"cost_pct_per_side": {"spot": .1, "perp": .06}, "initial_usdt": 1000.}
    return ledger.summarize(1), {"BONK": market}, volumes, plan


def test_reconcile_equal_base_hedge_funding_and_nonzero_archive_turnover():
    report, markets, volumes, plan = hedge_audit_fixture()
    evidence = holdout.audit_case(report, markets, volumes, plan, "spot_perp_hedge", .0005)
    assert evidence["fills"] == 4
    assert evidence["funding_cashflows"] == 1
    assert evidence["net_usdt"] == pytest.approx(report["net_usdt"])
    assert evidence["max_fill_to_hour_quote_pct"] > 0
    assert evidence["max_fill_to_previous_24h_quote_pct"] < evidence["max_fill_to_hour_quote_pct"]
    t = report["ledger"][0]["t"]
    volumes[("BONK", "spot", t)] = holdout.TradeVolume(0, 0)
    assert holdout.audit_case(report, markets, volumes, plan, "spot_perp_hedge", .0005)["zero_liquidity_fills"] == 1
    del volumes[("BONK", "spot", t)]
    with pytest.raises(ValueError, match="Liquidity history missing"):
        holdout.audit_case(report, markets, volumes, plan, "spot_perp_hedge", .0005)


def test_audit_detects_fabricated_funding_and_missing_for_held_position():
    report, markets, volumes, plan = hedge_audit_fixture()
    altered = copy.deepcopy(report)
    row = next(row for row in altered["ledger"] if row["event"] == "funding")
    row["rate"] = .0011
    with pytest.raises(ValueError, match="no matching historical settlement"):
        holdout.audit_case(altered, markets, volumes, plan, "spot_perp_hedge", .0005)
    altered["ledger"].remove(row)
    with pytest.raises(ValueError, match="Missing funding for a held perpetual"):
        holdout.audit_case(altered, markets, volumes, plan, "spot_perp_hedge", .0005)
