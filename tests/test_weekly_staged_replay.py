"""Contract checks on synthetic daily prices only. No pilot or network dependencies."""
from copy import deepcopy
from datetime import date

import pytest

from scripts.audit_staged_weekly import audit
from scripts.research_weekly_staged import DAY, Daily, run_case, short_pairs, staged_order
from scripts.weekly_loss_breakdown import attribute

D = date(2020, 1, 6)
S = "ETHUSDT"
END = D + 28 * DAY
PLAN = dict(assets=[S], initial_usdt=10000, lag_days=2, rebalance_band_pct=1,
            decision_spacing_days=7, fee_bps=10, slip_bps={"stress": 15},
            min_daily_quote_usdt=1000000, max_participation_pct=.1)


def bar(price, volume=10_000_000):
    return Daily(price+1, price-1, price, volume)


def market():
    return {S: {D + n*DAY: bar(150+n) for n in range(-90, 29)}}


def staged(tape):
    return run_case(tape, PLAN, D, END, "stage_vol", "stress")


def test_anchor_is_first_paid_price_and_clears_after_full_exit():
    tape = market()
    tape[S][D + 12*DAY] = bar(80)
    r = staged(tape)
    a, b, c, d = [j["signals"][S] for j in r["decisions"]]
    assert [a["target"], b["target"], c["target"]] == pytest.approx([.02, .08, 0])
    assert a["anchor"] is d["anchor"] is None
    assert b["anchor"] == c["anchor"] == pytest.approx(151 * 1.0015)
    assert d["target"] > 0 and d["target"] <= .02
    assert r["round_trips"] == 2
    assert audit(r, tape, D, END, [10, 15]) == r["fills"]
    r["ledger"][1]["units"] *= .9
    with pytest.raises(ValueError, match="Accounting"):
        audit(r, tape, D, END, [10, 15])


def test_later_highs_and_fill_price_do_not_resize_current_order():
    tape = market()
    original = staged(tape)
    for day in (6, 7, 8):
        tape[S][D + day*DAY] = bar(220)
    changed = staged(tape)
    assert changed["decisions"][:2] == original["decisions"][:2]
    assert changed["ledger"][1]["price"] != original["ledger"][1]["price"]
    assert changed["ledger"][1]["units"] == original["ledger"][1]["units"]


def test_never_average_down_and_band_still_applies():
    def delta(q, anchor):
        return staged_order(market(), PLAN, "stage_vol", D, 10000-148*q,
                            {S:q}, {S:anchor})["signals"][S]["quantity"]
    assert delta(.1, 170) == 0
    assert delta(5.3, 145) == 0
    assert delta(5.3, 170) < 0


def test_invalid_volume_is_not_zero_profit_or_a_valid_pair():
    tape = market()
    good = staged(tape)
    tape[S][D + DAY] = bar(151, 999999)
    failed = staged(tape)
    assert not failed["valid"] and "net_usdt" not in failed
    pairs = short_pairs([{"first":str(D), "cases":{"stress":{"rules":good, "stage_vol":failed}}}], "stress")
    assert pairs["matched"] == 0 and pairs["missing"] == [str(D)]
    assert pairs["without_best"] is None


def test_round_trip_partial_sales_and_corruption():
    rows = [dict(day=str(D+i*DAY), symbol=S, units=q, price=px, reference=px,
                 fee=1., slippage=0.) for i, q, px in [(1, 2, 100), (5, -1, 90), (15, -1, 80)]]
    r = dict(ledger=rows, equity=[dict(day=str(END))], fills=3, round_trips=1, gross_usdt=-30.,
             net_usdt=-33., fees_usdt=3., slippage_usdt=0., max_drawdown_pct=.33)
    w = {str(D): {"rules":{"stress":r,"base":r}, "buy_hold":{"stress":r}}}
    z = attribute(w)["summary"]
    assert z["short_net"] == z["signal_net"] == -33 and z["short_trips"] == 1
    corrupt = deepcopy(w)
    corrupt[str(D)]["rules"]["stress"]["ledger"][2]["units"] = -.9
    with pytest.raises(ValueError):
        attribute(corrupt)
