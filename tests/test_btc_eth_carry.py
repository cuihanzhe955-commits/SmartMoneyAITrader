import pytest

from scripts import research_btc_eth_carry as carry
from scripts.research_meme_modes import Market

H = 3600
OPEN, CLOSE = H * 48, H * 50


def group(t, units, spot, futures, reason):
    return [
        dict(event="fill", t=t, symbol="BTC", instrument="spot", quantity=units,
             reference=spot, execution=spot, fee=.05, reason=reason),
        dict(event="fill", t=t, symbol="BTC", instrument="perp", quantity=-units,
             reference=futures, execution=futures, fee=.03, reason=reason),
    ]


def test_hour_boundary_uses_last_published_funding_before_decision():
    decision = (OPEN - H) * 1000
    events = ((decision - H * 1000, decision - H * 1000 + 17, .0002),
              (decision, decision + 1, .001))
    assert carry.previous_funding(events, decision) == {
        "raw_settlement_ms": decision - H * 1000 + 17, "rate": .0002,
    }
    assert carry.previous_funding(events, decision + 1)["rate"] == .001
    with pytest.raises(ValueError, match="No published"):
        carry.previous_funding(events, decision - H * 1000)


def test_entry_cannot_use_a_rate_that_arrives_just_after_decision():
    decision = (OPEN - H) * 1000
    events = ((decision - H * 1000, decision - H * 1000, .0001),
              (decision, decision + 7, .0002))
    tape = {"BTC": Market({}, events)}
    fills = group(OPEN, 2, 100, 102, "funding_gate") + group(CLOSE, -2, 115, 116, "预定窗口收盘")
    with pytest.raises(ValueError, match="last observation"):
        carry.audit_hedge(fills, tape, "spot_perp_hedge")


def test_basis_pnl_uses_change_in_premium_on_equal_base_legs():
    decision = (OPEN - H) * 1000
    tape = {"BTC": Market({}, ((decision, decision, .0002),))}
    fills = group(OPEN, 2, 100, 102, "funding_gate") + group(CLOSE, -2, 115, 116, "预定窗口收盘")
    [round_trip] = carry.audit_hedge(fills, tape, "spot_perp_hedge")
    assert round_trip["basis_pnl_usdt"] == pytest.approx(2)
    assert round_trip["entry"]["basis_bps"] == 200
    assert round_trip["entry"]["raw_settlement_ms"] == decision
    assert round_trip["entry"]["fees_usdt"] + round_trip["exit"]["fees_usdt"] == pytest.approx(.16)
    assert round_trip["exit"]["reason"] == "预定窗口收盘"


def test_exit_signal_keeps_last_positive_funding_out_of_the_close_rule():
    entry, exit_ = ((t - H) * 1000 for t in (OPEN, CLOSE))
    fills = group(OPEN, 2, 100, 102, "entry") + group(CLOSE, -2, 115, 116, "rate_exit")
    with pytest.raises(ValueError, match="last observation"):
        carry.audit_hedge(fills, {"BTC": Market({}, ((entry, entry, .0002),))}, "spot_perp_hedge")
    tape = {"BTC": Market({}, ((entry, entry, .0002), (exit_, exit_, 0)))}
    [trade] = carry.audit_hedge(fills, tape, "spot_perp_hedge")
    assert trade["exit"]["rate"] == 0


def test_basis_audit_rejects_an_unpaired_or_mismatched_hedge():
    tape = {"BTC": Market({}, ())}
    fills = group(OPEN, 2, 100, 102, "always")
    with pytest.raises(ValueError, match="Missing a hedge leg"):
        carry.audit_hedge(fills[:1], tape, "hedged_hold")
    fills[-1]["quantity"] = -1.9
    with pytest.raises(ValueError, match="equal base amount"):
        carry.audit_hedge(fills, tape, "hedged_hold")
