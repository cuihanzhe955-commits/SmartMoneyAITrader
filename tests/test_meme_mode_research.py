import pytest

from scripts import research_meme_modes as modes


def price_tape():
    bars = {3600: (1., 1., 1.), 7200: (1.5, 1.5, 1.5)}
    return modes.Market({kind: bars for kind in modes.PRICE_KINDS}, ())


def test_contract_multiplier_and_inclusive_timestamps_are_normalized():
    ts = 1_700_002_800
    ts -= ts % modes.HOUR
    raw = [ts * 1000, 12, 13, 11, 12, 1, (ts + 3600) * 1000 - 1]
    stamp, bar = modes.closed_bar(raw, 1000)
    assert stamp == ts + 3600
    assert bar == pytest.approx((.013, .011, .012))
    assert modes.funding_clock(3_600_008) == 3_600_000
    assert modes.funding_clock(3_620_000) == 3_620_000


def test_hedge_uses_equal_token_units_and_reconciles_both_legs_and_funding():
    market = price_tape()
    ledger = modes.Ledger(1000., {"spot": .001, "perp": .0006}, .0005)
    ledger.order(market, "PEPE", 3600, "spot_perp_hedge", 1, 100., "测试")
    spot, perp = ledger.positions["PEPE"]
    assert spot.quantity == -perp.quantity
    ledger.apply_funding(market, "PEPE", 7_200_000, 7_200_012, .001)
    ledger.order(market, "PEPE", 7200, "spot_perp_hedge", 0, 0., "结算")
    report = ledger.summarize(1)
    assert report["gross_price_usdt"] == pytest.approx(0.)
    assert report["funding_usdt"] == pytest.approx(spot.quantity * 1.5 * .001)
    assert report["net_usdt"] == pytest.approx(
        report["funding_usdt"] - report["fees_usdt"] - report["slippage_usdt"]
    )
    assert report["fills"] == 4


def test_cash_paid_by_a_perpetual_long_on_positive_funding():
    ledger = modes.Ledger(1000., {"spot": .001, "perp": .0006}, .0005)
    market = price_tape()
    ledger.order(market, "DOGE", 3600, "perp_long_short", 1, 100., "测试")
    ledger.apply_funding(market, "DOGE", 7_200_000, 7_200_000, .002)
    assert ledger.funding < 0
