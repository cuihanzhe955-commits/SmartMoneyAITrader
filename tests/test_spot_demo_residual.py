"""Post-ack inventory, clock and recovery tests with synthetic Demo receipts only."""

import json
from decimal import Decimal as D

import pytest

from scripts.spot_demo_ledger import paper, STEP
from scripts.spot_demo_wire import DemoError
import test_spot_demo_orders as synthetic
from test_spot_demo_ledger import DAY7, make_signal


demo, SYMBOL = synthetic.demo, synthetic.SYMBOL


def test_confirmed_residual_can_be_sold_once_with_a_different_id(demo):
    s, api, ledger = demo.session, demo.api, demo.ledger
    s.test(demo.quotes)
    s.step(demo.signal, demo.key, demo.quotes)
    demo.state.now += STEP
    api.partial_sell = True
    with pytest.raises(DemoError, match="仍有部分成交"):
        s.step(None, None, demo.quotes)
    assert not s.ready
    with pytest.raises(DemoError, match="请先完成"):
        s.step(None, None, demo.quotes)
    assert len(api.posts) == 2
    s.sync()
    api.partial_sell = False
    assert not s.step(None, None, demo.quotes)["inventory"]
    assert not s.step(None, None, demo.quotes)["inventory"]
    assert len({p["newClientOrderId"] for p in api.posts}) == len(api.posts) == 3
    assert [D(p["quantity"]) for p in api.posts[1:]] == [D(".399"), D(".249")]
    assert [r["part"] for r in ledger.rows(s.who)] == [0, 0, 1]
    assert not ledger.uncertain()


def test_unknown_exit_cannot_create_a_new_exit_without_proof(demo):
    s, api = demo.session, demo.api
    s.test(demo.quotes)
    s.step(demo.signal, demo.key, demo.quotes)
    demo.state.now += STEP
    api.timeout = True
    api.visible = False
    with pytest.raises(DemoError, match="不重复提交"):
        s.step(None, None, demo.quotes)
    with pytest.raises(DemoError, match="not found"):
        s.sync()
    assert len(api.posts) == 2
    assert demo.ledger.summary(s.who, demo.quotes(), demo.state.now)["nav"] is None
    api.timeout = False
    api.visible = True
    s.sync()
    assert not s.step(None, None, demo.quotes)["inventory"]
    assert len(api.posts) == 2


@pytest.mark.parametrize("late", [False, True])
def test_entry_before_intent_must_reuse_plan_within_deadline(demo, late):
    s, api = demo.session, demo.api
    s.test(demo.quotes)
    api.before_post = lambda: setattr(demo.state, "active", False)
    with pytest.raises(DemoError, match="已停止"):
        s.step(demo.signal, demo.key, demo.quotes)
    assert not api.posts and not demo.ledger.uncertain()
    api.before_post = lambda: None
    demo.state.active = True
    demo.state.now += 120000 if late else 110000
    s.sync()
    for i in range(2):
        result = s.step(demo.signal, demo.key, demo.quotes)
    assert len(api.posts) == (0 if late else 1)
    assert result["missed"] == ([SYMBOL] if late else [])


def test_sub_lot_residual_is_retained_in_inventory_and_budget(monkeypatch, demo):
    s, api = demo.session, demo.api
    s.test(demo.quotes)
    real = api.record_fill

    def subtract_base_fee(fields):
        result = real(fields)
        if fields["side"] == "BUY":
            api.trades[len(api.posts)][0]["commission"] = "0.0014"
        return result

    api.record_fill = subtract_base_fee
    s.step(demo.signal, demo.key, demo.quotes)
    assert demo.ledger.allocation(s.who)[1][SYMBOL] == D(".3986")
    demo.state.now += STEP
    signal, key = make_signal(
        monkeypatch,
        DAY7,
        weekly_overrides={k: [-0.01, -0.01, -0.01] for k in (SYMBOL, "ETHUSDT", "NEARUSDT")},
    )
    result = s.step(signal, key, demo.quotes)
    assert len(api.posts) == 2 and api.posts[1]["quantity"] == "0.398"
    assert D(result["inventory"][SYMBOL]) == D(".0006")
    assert D(json.loads(demo.ledger.latest(s.who)["details"])["carry"][SYMBOL]) == D(".0006")
    assert result["nav"] == pytest.approx(float(D(result["cash"]) + D(".06")))


def test_unknown_fee_value_suspends_nav_without_fabricating_a_price(demo):
    s, api = demo.session, demo.api
    s.test(demo.quotes)
    real = api.record_fill

    def bnb_fee(fields):
        result = real(fields)
        api.trades[len(api.posts)][0]["commissionAsset"] = "BNB"
        return result

    api.record_fill = bnb_fee
    result = s.step(demo.signal, demo.key, demo.quotes)
    assert result["unpriced"] == ["BNB"] and result["nav"] is None
    assert result["other_fees"]["BNB"] == "0.001"


def test_stale_mark_waits_for_a_new_observation_and_never_rebuys(demo):
    who = "paper.half"
    quotes = demo.quotes()
    now = demo.state.now
    mark = lambda q, t: paper(demo.ledger, who, demo.signal, demo.key, q, t)
    first = mark(quotes, now)
    assert first["nav"] is not None
    assert mark(quotes, now + 6000)["nav"] == first["nav"]
    assert mark(quotes, now + 6001)["nav"] is None
    demo.state.now = now + 8000
    next_mark = mark(demo.quotes(), demo.state.now)
    assert next_mark["nav"] == first["nav"] and next_mark["count"] == first["count"]
    assert demo.ledger.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
