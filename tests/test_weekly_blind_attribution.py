"""Small independent example with friction and non-trading days."""
from datetime import date
from types import SimpleNamespace

import pytest

from scripts.verify_weekly_blind_ledgers import DAY, explain, exposures


def _book(q):
    day = date(2020, 1, 1)
    bars = {"X":{day+i*DAY: SimpleNamespace(close=c) for i,c in enumerate((98.,100.,80.,110.))}}
    fees = q * .10
    fills = [{"day":str(day+i*DAY),"symbol":"X","units":n,"fee":fees,"slippage":fees}
             for i,n in [(1,q),(3,-q)]]
    curve = [{"day":str(day+i*DAY),"nav":10000.+q*v}
             for i,v in enumerate((-.2,-20.2,9.6),1)]
    return {"ledger":fills,"equity":curve,"net_usdt":9.6*q}, bars, day


def test_more_capital_alone_is_not_timing_skill():
    full,bars,day = _book(2)
    half,_,_ = _book(1)
    assert exposures(full,bars,day)[0]["X"] == 360
    audit = explain({"enriched":full,"half":half},bars,day)
    assert audit["delta_vs_half"] == pytest.approx(9.6)
    assert audit["residual"] == pytest.approx(0.)
    assert audit["delta_without_best"] == pytest.approx(0.)


def test_bad_daily_mark_and_unmatched_fill_are_rejected():
    row, bars, day = _book(1)
    row["equity"][1]["nav"] += .01
    with pytest.raises(ValueError, match="Accounting mismatch"):
        exposures(row,bars,day)
    row,bars,day = _book(1)
    row["ledger"].append(dict(row["ledger"][-1],day=str(day+4*DAY)))
    with pytest.raises(ValueError, match="Unmatched attribution"):
        exposures(row,bars,day)
