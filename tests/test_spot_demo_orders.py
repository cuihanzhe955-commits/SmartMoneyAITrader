"""Offline order and reconciliation tests using synthetic Demo exchange replies."""

from copy import deepcopy
from decimal import Decimal as D
import json
from types import SimpleNamespace

import pytest

from scripts.spot_demo_ledger import Ledger, owner
from scripts.spot_demo_orders import DemoSession, limit_order, receipt
from scripts.spot_demo_wire import DemoError
from test_spot_demo_ledger import DAY0, TS0, make_quotes, make_signal


SYMBOL = "BTCUSDT"


def exchange_info(symbol):
    return {
        "symbols": [
            dict(
                symbol=symbol,
                status="TRADING",
                isSpotTradingAllowed=True,
                orderTypes=["LIMIT"],
                filters=[
                    dict(filterType="PRICE_FILTER", tickSize="0.05", minPrice="0.05", maxPrice="10000"),
                    dict(filterType="LOT_SIZE", stepSize="0.001", minQty="0.001", maxQty="10"),
                    dict(filterType="NOTIONAL", minNotional="10", maxNotional="100"),
                ],
            )
        ]
    }


class FakeApi:
    def __init__(self, state, ledger):
        self.state = state
        self.ledger = ledger
        self.uid = 101
        self.can_trade = True
        self.open_orders = []
        self.before_post = lambda: None
        self.timeout = False
        self.visible = True
        self.partial_sell = False
        self.requests = []
        self.posts = []
        self.orders = {}
        self.trades = {}
        self.disconnects = 0

    def disconnect(self):
        self.disconnects += 1

    def call(self, verb, name, before_send=None, **fields):
        self.requests.append((verb, name, fields))
        if (verb, name) == ("GET", "account"):
            return dict(
                accountType="SPOT",
                uid=self.uid,
                canTrade=self.can_trade,
                balances=[
                    dict(asset=s, free=q) for s, q in (("USDT", "1000"), ("BTC", "10"), ("ETH", "10"))
                ],
                commissionRates=dict(taker="0.001", buyer="0", seller="0"),
            )
        if (verb, name) == ("GET", "openOrders"):
            return self.open_orders
        if (verb, name) == ("GET", "exchangeInfo"):
            return exchange_info(fields["symbol"])
        if (verb, name) == ("GET", "ticker/24hr"):
            return dict(
                symbol=fields["symbol"],
                closeTime=self.state.now,
                bidPrice="100.00",
                askPrice="100.10",
                lastPrice="100.05",
                bidQty="10",
                askQty="10",
                quoteVolume="2000000",
            )
        if (verb, name) == ("POST", "order/test"):
            assert before_send is None
            return {}
        if (verb, name) == ("POST", "order"):
            self.before_post()
            before_send()
            return self.record_fill(fields)
        if (verb, name) == ("GET", "order"):
            if not self.visible:
                raise DemoError("Synthetic order lookup not found", -2013)
            order = self.orders[fields["origClientOrderId"]]
            assert order["symbol"] == fields["symbol"]
            return order
        if (verb, name) == ("GET", "myTrades"):
            fills = self.trades[fields["orderId"]]
            assert fills[0]["symbol"] == fields["symbol"] and fields["limit"] == 1000
            return fills
        raise AssertionError((verb, name, fields))

    def record_fill(self, fields):
        cid = fields["newClientOrderId"]
        (pending,) = self.ledger.uncertain()
        assert pending["id"] == cid and pending["status"] == "INTENT"
        assert self.requests[-2] == ("POST", "order/test", fields)
        assert cid not in self.orders, "Client order was sent twice"
        self.posts.append(fields)
        order_id = len(self.posts)
        symbol, side = fields["symbol"], fields["side"]
        size = D(fields["quantity"])
        if side == "BUY":
            price = D("100.10")
            executions = [(D("0.2"), "BTC", "0.001"), (D("0.2"), "USDT", "0.01")]
        else:
            price = D("100")
            executions = [(D("0.150") if self.partial_sell else size, "USDT", "0.02")]
        fills = [
            dict(
                id=order_id * 10 + i,
                orderId=order_id,
                symbol=symbol,
                isBuyer=side == "BUY",
                price=str(price),
                qty=str(q),
                quoteQty=str(q * price),
                commission=fee,
                commissionAsset=asset,
                time=self.state.now,
            )
            for i, (q, asset, fee) in enumerate(executions)
        ]
        filled = sum(D(f["qty"]) for f in fills)
        assert filled <= size
        self.orders[cid] = dict(
            orderId=order_id,
            clientOrderId=cid,
            symbol=symbol,
            side=side,
            type=fields["type"],
            timeInForce=fields["timeInForce"],
            origQty=str(size),
            price=fields["price"],
            executedQty=str(filled),
            cummulativeQuoteQty=str(filled * price),
            status="FILLED" if filled == size else "EXPIRED",
        )
        self.trades[order_id] = fills
        if self.timeout:
            raise TimeoutError("Synthetic response lost after virtual acceptance")
        return dict(clientOrderId=cid, symbol=symbol)


@pytest.fixture
def demo(monkeypatch, tmp_path):
    state = SimpleNamespace(now=TS0, active=True, quote_lag=0)

    def quotes():
        return make_quotes(state.now - state.quote_lag)

    ledger = Ledger(tmp_path)
    api = FakeApi(state, ledger)
    session = DemoSession(api, ledger, lambda: state.active, now=lambda: state.now)
    signal, key = make_signal(
        monkeypatch,
        DAY0,
        adverse_overrides={
            "ETHUSDT": [0.9] * 3,
            "NEARUSDT": [0.9] * 3,
        },
    )
    try:
        yield SimpleNamespace(
            state=state, api=api, ledger=ledger, session=session, quotes=quotes, signal=signal, key=key
        )
    finally:
        ledger.close()


def test_disabled_step_requires_test_and_arm(demo):
    session, api = demo.session, demo.api
    assert session.sync() == dict(
        connected=True, ready=True, tested=False, free="1000", open=0, unresolved=0
    )
    with pytest.raises(DemoError, match="请先完成"):
        session.step(demo.signal, demo.key, demo.quotes)
    api.can_trade = False
    with pytest.raises(DemoError, match="未开放现货交易权限"):
        session.test(demo.quotes)
    assert not [r for r in api.requests if r[0] == "POST"]
    api.can_trade = True
    demo.state.active = False
    assert session.test(demo.quotes)["tested"]
    with pytest.raises(DemoError, match="请先完成"):
        session.step(demo.signal, demo.key, demo.quotes)
    assert [r[1] for r in api.requests if r[0] == "POST"] == ["order/test"]
    assert demo.ledger.latest(session.who) is None


def test_tick_step_budget_and_notional():
    info, quote = exchange_info(SYMBOL), make_quotes(TS0)[SYMBOL]
    buy = limit_order(info, quote, "BUY", D("75"))
    sell = limit_order(info, quote, "SELL", D("0.3999"))
    assert (buy["price"], buy["quantity"], buy["type"], buy["timeInForce"]) == (
        "100.25",
        "0.748",
        "LIMIT",
        "IOC",
    )
    assert D(buy["price"]) * D(buy["quantity"]) <= D("75")
    assert (sell["price"], sell["quantity"], sell["timeInForce"]) == ("99.85", "0.399", "IOC")
    for side, amount in (("BUY", "10"), ("SELL", "0.100"), ("SELL", "1.1")):
        with pytest.raises(DemoError, match="名义金额|超过上限"):
            limit_order(info, quote, side, D(amount))


@pytest.mark.parametrize("partial_sell", [False, True])
def test_expiry_only_sells_reconciled_inventory(demo, partial_sell):
    session, api, ledger = demo.session, demo.api, demo.ledger
    session.test(demo.quotes)
    summary = session.step(demo.signal, demo.key, demo.quotes)
    (buy,) = ledger.rows(session.who)
    proof = json.loads(buy["evidence"])
    assert buy["status"] == "EXPIRED" and D(proof["qty"]) == D("0.4")
    assert D(proof["quote"]) == D("40.04") and len(proof["trades"]) == 2
    assert proof["fees"] == {"BTC": "0.001", "USDT": "0.01"}
    assert ledger.allocation(session.who) == (
        D("9959.95"),
        {SYMBOL: D("0.399")},
        D("0.01"),
        {"BTC": D("0.001")},
    )
    demo.state.now = summary["deadline"] - 1
    assert session.step(None, None, demo.quotes)["count"] == 1
    assert [p["side"] for p in api.posts] == ["BUY"]

    api.partial_sell = partial_sell
    demo.state.now += 1
    if partial_sell:
        with pytest.raises(DemoError, match="仍有部分成交"):
            session.step(None, None, demo.quotes)
        expected = D("9974.93"), {SYMBOL: D("0.249")}, "EXPIRED"
    else:
        assert session.step(None, None, demo.quotes)["count"] == 2
        expected = D("9999.83"), {}, "FILLED"
    _, sell = api.posts
    assert (sell["side"], sell["symbol"], sell["quantity"]) == ("SELL", SYMBOL, "0.399")
    assert ledger.rows(session.who)[-1]["status"] == expected[2]
    assert ledger.allocation(session.who) == (*expected[:2], D("0.03"), {"BTC": D("0.001")})


def test_receipt_rejects_wrong_id_duplicate_and_unbalanced_fills(demo):
    session, api = demo.session, demo.api
    session.test(demo.quotes)
    session.step(demo.signal, demo.key, demo.quotes)
    (intent,) = demo.ledger.rows(session.who)
    order, fills = api.orders[intent["id"]], api.trades[1]
    assert receipt(intent, dict(order, status="PARTIALLY_FILLED"), None) is None
    with pytest.raises(DemoError, match="委托不对应"):
        receipt(intent, dict(order, clientOrderId="wrong"), fills)
    with pytest.raises(DemoError, match="成交重复"):
        receipt(intent, order, [fills[0], fills[0]])
    with pytest.raises(DemoError, match="尚未全部对账"):
        receipt(intent, order, fills[:1])
    bad_price = deepcopy(fills)
    bad_price[0].update(price="100.30", quoteQty="20.06")
    with pytest.raises(DemoError, match="成交价格或金额"):
        receipt(intent, order, bad_price)


def test_sync_rejects_open_orders_and_changed_account(demo):
    session, api = demo.session, demo.api
    api.open_orders = [{"orderId": 99}]
    with pytest.raises(DemoError, match="模拟账户有挂单"):
        session.test(demo.quotes)
    assert session.status()["open"] == 1 and not session.ready and not session.tested
    api.open_orders = []
    api.uid += 1
    with pytest.raises(DemoError, match="模拟账户身份已变化"):
        session.sync()
    assert not session.ready and not [r for r in api.requests if r[0] == "POST"]


@pytest.mark.parametrize(
    ("change", "value", "message"),
    [
        ("quote_lag", 6001, "行情过期或缺失"),
        ("active", False, "委托已停止"),
    ],
)
def test_before_send_rechecks_quote_and_arm(demo, change, value, message):
    session, api = demo.session, demo.api
    session.test(demo.quotes)
    api.before_post = lambda: setattr(demo.state, change, value)
    with pytest.raises(DemoError, match=message):
        session.step(demo.signal, demo.key, demo.quotes)
    assert [r[:2] for r in api.requests][-1] == ("POST", "order")
    assert not api.posts and not session.ready
    assert not demo.ledger.rows(session.who) and not demo.ledger.uncertain()


def test_lost_post_response_reconciles_same_order_once_on_reconnect(demo):
    session, api, ledger = demo.session, demo.api, demo.ledger
    session.test(demo.quotes)
    api.timeout, api.visible = True, False
    with pytest.raises(DemoError, match="不重复提交"):
        session.step(demo.signal, demo.key, demo.quotes)
    (intent,) = ledger.uncertain()
    assert intent["status"] == "UNKNOWN" and intent["evidence"] is None
    assert intent["id"] == api.posts[0]["newClientOrderId"] and not session.ready
    assert ledger.allocation(owner(101)) == (D("10000"), {}, D("0"), {})
    with pytest.raises(DemoError, match="请先完成"):
        session.step(demo.signal, demo.key, demo.quotes)
    with pytest.raises(DemoError, match="Synthetic order lookup not found"):
        session.sync()

    session.disconnect()
    api.uid, api.visible = 102, True
    with pytest.raises(DemoError, match="其他模拟账户有未确认委托"):
        session.sync()
    session.disconnect()
    api.uid = 101
    assert session.sync()["unresolved"] == 0
    assert session.ready and not session.tested and api.disconnects == 2
    (posted,) = api.posts
    lookups = [p for verb, name, p in api.requests if (verb, name) == ("GET", "order")]
    assert lookups == [dict(symbol=SYMBOL, origClientOrderId=posted["newClientOrderId"])] * 2
    (recovered,) = ledger.rows(owner(101))
    assert recovered["id"] == intent["id"] and recovered["status"] == "EXPIRED"
    expected = D("9959.95"), {SYMBOL: D("0.399")}, D("0.01"), {"BTC": D("0.001")}
    assert ledger.allocation(owner(101)) == expected
    assert session.sync()["unresolved"] == 0
    assert ledger.allocation(owner(101)) == expected and len(api.posts) == 1
