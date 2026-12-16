"""Regression checks for primary gates, audit independence and adverse labels."""
from copy import deepcopy
from datetime import date
from types import SimpleNamespace

import pytest

from scripts.research_weekly_spot import DAY
from scripts.verify_weekly_budget import verify_book
from scripts.weekly_budget_book import replay
from scripts.weekly_budget_eval import check
from scripts.weekly_budget_uncertainty import intervals


def test_matched_costs_audited_with_net_and_flat_week_boundaries():
    start = date(2024,1,1)
    bars = {start+(i+1)*DAY:SimpleNamespace(opening=10+i,high=12+i,low=9+i,close=11+i,quote=1e7)
            for i in range(15)}
    tape={"X":bars}
    targets=[{"X":200.},{"X":200.}]
    g=dict(start=str(start-DAY),n=2,weekly=[dict(targets=dict(ai=t)) for t in targets])
    for mode,arm in [("weekly","ai"),("daily","ai_daily"),("net","ai_net")]:
        r=replay(tape,start,targets,(10,15),mode=mode)
        assert verify_book(tape,g,arm,r,(10,15)) == r["fills"]
        if mode=="daily":
            assert r["marked_days"] == pytest.approx(2800.)
        for key in ("cash","units","fee","reference"):
            tampered=deepcopy(r)
            tampered["ledger"][0][key] += .01
            with pytest.raises(ValueError):
                verify_book(tape,g,arm,tampered,(10,15))


def test_promotion_requires_all_gates_even_with_positive_net():
    metric={"risk":{"mse":.01},"basic":{"mse":.02},"prior":{"mse":.05}}
    stats={"rank_weeks":30,"scores":{"growth":metric,"downside":metric}}
    b={arm+suffix:dict(net=10 if arm=="ai" else 5,dd=5.,valid=True)
       for arm in ("ai","half") for suffix in ("","_daily","_net","_lag")}
    p=dict(excess=5,interval=[.001,.2],top_ai={"ai":{"net":6}},top_excess={"excess":1})
    cases={k:deepcopy(dict(arms=b,pair=p)) for k in ("base","stress")}
    assert all(check(stats,cases).values())
    cases["stress"]["pair"]["top_excess"]["excess"]=0
    assert not check(stats,cases)["stress"]
    cases["base"]["pair"]["top_ai"]["ai"]["net"]=-1
    assert not check(stats,cases)["base"]
    cases["stress"]["arms"]["ai_lag"]={"valid":False}
    assert not check(stats,cases)["lag"]
    stats["rank_weeks"]=29
    assert not check(stats,cases)["rank_count"]
    stats["scores"]["growth"]["risk"]["mse"]=.021
    assert not check(stats,cases)["growth"]


def test_forecasts_keep_symbols_on_same_date_and_empty_weeks():
    labels = [dict(day="d0",observed=[0,0],risk=[0,1],basic=[1,0]),
              dict(day="d0",observed=[0,0],risk=[1,0],basic=[0,1])]
    book = dict(stats=dict(labels=labels,n=2),weekly=[dict(decision=f"d{i}") for i in range(8)])
    counts = intervals(book)
    assert 0 < counts[0][0] < 2000
    assert counts[0] == counts[1] and counts[0][1:] == [0.,0.]
    book["weekly"] = book["weekly"][1:]
    with pytest.raises(ValueError,match="Incomplete forecast clock"):
        intervals(book)
