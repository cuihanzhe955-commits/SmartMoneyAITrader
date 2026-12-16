"""Explicitly armed Binance Spot Demo IOC execution. No production endpoint or fallback."""

from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
import json
import re

from scripts.spot_demo_market import SYMBOLS, millis
from scripts.spot_demo_quotes import parse_tickers
from scripts.spot_demo_ledger import (
    ZERO,
    FEE,
    SLIP,
    CLOSED,
    MAX_TICKET,
    fresh,
    require,
    dec,
    fmt,
    owner,
    candidates,
)
from scripts.spot_demo_wire import DemoError
from scripts.weekly_learning_store import digest, encode


def unpack_account(raw):
    require(isinstance(raw, dict) and raw.get("accountType") == "SPOT", "账户类型必须为现货模拟")
    who = owner(raw.get("uid"))
    balances = {}
    allowed = {"USDT"} | {s[:-4] for s in SYMBOLS}
    for item in raw["balances"]:
        asset = item["asset"]
        if asset in allowed:
            require(asset not in balances, "模拟余额重复")
            balances[asset] = dec(item["free"])
    rates = raw["commissionRates"]
    fee = max(FEE, dec(rates["taker"]) + max(dec(rates["buyer"]), dec(rates["seller"])))
    require(fee < Decimal("0.01"), "模拟手续费超出实验上限")
    return who, balances, fee, raw.get("canTrade") is True


def quantize(value, step, rounding):
    return (value / step).to_integral_value(rounding=rounding) * step


def limit_order(info, q, side, amount):
    """Return bounded limit and quantity for an unleveraged IOC, using demo rules."""
    symbol = q["symbol"]
    choices = info["symbols"]
    require(len(choices) == 1 and choices[0]["symbol"] == symbol and symbol in SYMBOLS, "模拟交易对不匹配")
    venue = choices[0]
    require(
        venue.get("status") == "TRADING"
        and venue.get("isSpotTradingAllowed") is True
        and "LIMIT" in venue.get("orderTypes", [])
        and side in ("BUY", "SELL"),
        "模拟盘不支持此现货交易对",
    )
    filters = {r["filterType"]: r for r in venue["filters"]}
    require(len(filters) == len(venue["filters"]), "模拟盘交易规则重复")
    p, lot = filters["PRICE_FILTER"], filters["LOT_SIZE"]
    tick, step = dec(p["tickSize"], True), dec(lot["stepSize"], True)
    buy = side == "BUY"
    price = dec(q["ask" if buy else "bid"], True)
    cap = dec(amount, True)
    # Do not cross beyond the 15 bp cap, even by one tick.
    limit = quantize(price * (1 + SLIP if buy else 1 - SLIP), tick, ROUND_FLOOR if buy else ROUND_CEILING)
    require((limit >= price if buy else limit <= price) and limit > 0, "模拟报价精度不匹配")
    size = quantize(cap / limit if buy else cap, step, ROUND_FLOOR)
    require(size > 0 and size <= dec(q["ask_qty" if buy else "bid_qty"], True), "模拟盘首档深度不足")
    require(not buy or size * limit <= min(MAX_TICKET, cap), "模拟开仓预算超限")
    for item, val, suffix in ((p, limit, "Price"), (lot, size, "Qty")):
        lo, hi = dec(item["min" + suffix]), dec(item["max" + suffix])
        require(val >= lo and (not hi or val <= hi), "模拟价格或数量超出交易规则")
    require("NOTIONAL" in filters or "MIN_NOTIONAL" in filters, "缺少最小名义金额规则")
    for k in ("NOTIONAL", "MIN_NOTIONAL"):
        if k in filters:
            n = filters[k]
            high = dec(n.get("maxNotional", "0"))
            require(
                size * limit >= dec(n["minNotional"], True) and (not high or size * limit <= high),
                "低于模拟盘最小可成交金额或超过上限",
            )
    return dict(
        symbol=symbol, type="LIMIT", timeInForce="IOC", side=side, price=fmt(limit), quantity=fmt(size)
    )


def below_minimum(info, book, qty):
    """Only classify a verified tiny, untradeable residual. Never write it off."""
    rows = info["symbols"]
    require(
        len(rows) == 1
        and rows[0]["symbol"] == book["symbol"]
        and rows[0]["status"] == "TRADING"
        and rows[0].get("isSpotTradingAllowed") is True,
        "无法确认模拟盘零头",
    )
    filters = {r["filterType"]: r for r in rows[0]["filters"]}
    require(len(filters) == len(rows[0]["filters"]), "模拟交易规则重复")
    lot = filters["LOT_SIZE"]
    step = dec(lot["stepSize"], True)
    minima = [dec(filters[k]["minNotional"], True) for k in ("NOTIONAL", "MIN_NOTIONAL") if k in filters]
    require(minima, "缺少最小名义金额规则")
    ask = dec(book["ask"], True)
    valid = quantize(dec(qty, True), step, ROUND_FLOOR)
    return qty * ask <= 1 and (not valid or valid < dec(lot["minQty"]) or valid * ask < max(minima))


def receipt(intent, order, fills):
    """A terminal order alone cannot prove the execution prices and commission assets."""
    oid, s, side = order["orderId"], intent["sym"], intent["side"]
    status = order["status"]
    require(
        type(oid) is int
        and oid >= 0
        and order["symbol"] == s
        and order["side"] == side
        and order["clientOrderId"] == intent["id"]
        and order["type"] == "LIMIT"
        and order["timeInForce"] == "IOC"
        and dec(order["origQty"]) == dec(intent["qty"])
        and dec(order["price"]) == dec(intent["px"]),
        "回报与模拟委托不对应",
    )
    if status not in CLOSED:
        require(status in ("PARTIALLY_FILLED", "NEW", "PENDING_NEW", "PENDING_CANCEL"), "模拟订单状态未知")
        return None
    require(isinstance(fills, list) and len(fills) < 1000, "成交列表缺失或需要分页核对")
    trades, seen, fees = [], set(), {}
    qty, value = ZERO, ZERO
    for f in fills:
        tid, asset = f["id"], f["commissionAsset"]
        require(
            type(tid) is int
            and tid >= 0
            and tid not in seen
            and f["orderId"] == oid
            and f["symbol"] == s
            and f["isBuyer"] is (side == "BUY")
            and isinstance(asset, str)
            and re.fullmatch("[A-Z0-9]{1,20}", asset),
            "模拟成交重复或归属有误",
        )
        seen.add(tid)
        price, units, quote = dec(f["price"], True), dec(f["qty"], True), dec(f["quoteQty"], True)
        limit = dec(intent["px"])
        require(
            (price <= limit if side == "BUY" else price >= limit)
            and abs(price * units - quote) <= Decimal("0.0000001"),
            "模拟成交价格或金额不符",
        )
        commission = dec(f["commission"])
        require(type(f["time"]) is int and f["time"] >= intent["ts"] - 5000, "成交早于委托")
        fees[asset] = fees.get(asset, ZERO) + commission
        qty += units
        value += quote
        trades.append(
            dict(
                id=tid,
                qty=fmt(units),
                price=fmt(price),
                quote=fmt(quote),
                asset=asset,
                commission=fmt(commission),
                ts=f["time"],
            )
        )
    require(
        qty == dec(order["executedQty"]) <= dec(intent["qty"])
        and abs(value - dec(order["cummulativeQuoteQty"])) <= Decimal("0.0000001")
        and (status != "FILLED" or qty == dec(intent["qty"]))
        and (status != "REJECTED" or not qty),
        "模拟成交尚未全部对账",
    )
    return dict(
        environment="spot_demo",
        order=oid,
        qty=fmt(qty),
        quote=fmt(value),
        fees={k: fmt(v) for k, v in fees.items()},
        trades=trades,
    )


class DemoSession:
    """Use only from one worker. Reconnect never grants permission to trade."""

    def __init__(self, api, ledger, active, now=millis):
        self.api, self.ledger, self.active, self.now = api, ledger, active, now
        self.who = None
        self.tested = False
        self.fee, self.free, self.trade = FEE, {}, False
        self.ready = False
        self.open_count = None

    def disconnect(self):
        self.api.disconnect()
        self.who, self.free, self.ready, self.tested = None, {}, False, False

    def _recover(self, row):
        s = row["sym"]
        require(row["owner"] == self.who, "其他模拟账户有未确认委托，请用原模拟账户核验")
        order = self.api.call("GET", "order", symbol=s, origClientOrderId=row["id"])
        fills = []
        if order["status"] in CLOSED and dec(order["executedQty"]) > 0:
            fills = self.api.call("GET", "myTrades", symbol=s, orderId=order["orderId"], limit=1000)
        proof = receipt(row, order, fills)
        self.ledger.reconcile(row, order["status"], proof)
        require(proof is not None, "IOC 委托尚未终结，暂停新单并继续对账")
        return proof

    def sync(self):
        self.ready = False
        who, balances, rate, trade = unpack_account(self.api.call("GET", "account"))
        require(not self.who or self.who == who, "模拟账户身份已变化")
        self.who = who
        self.free, self.fee, self.trade = balances, rate, trade
        unsettled = self.ledger.uncertain()
        for row in unsettled:
            self._recover(row)
        if unsettled:
            confirmed, balances, rate, trade = unpack_account(self.api.call("GET", "account"))
            require(confirmed == who, "模拟账户身份已变化")
            self.free, self.fee, self.trade = balances, rate, trade
        open_orders = self.api.call("GET", "openOrders")
        require(isinstance(open_orders, list), "无法核验模拟挂单")
        self.open_count = len(open_orders)
        require(not open_orders, "模拟账户有挂单，请在官方模拟盘核对。不会代撤其他订单")
        _, positions, _, _ = self.ledger.allocation(who)
        for sym, qty in positions.items():
            require(
                self.free.get(sym[:-4], ZERO) >= qty, "模拟账户库存少于本机账本，请检查账户重置或外部操作"
            )
        self.ready = self.trade
        return self.status()

    def status(self):
        return dict(
            connected=bool(self.who),
            ready=self.ready,
            tested=self.tested,
            free=fmt(self.free.get("USDT", ZERO)),
            open=self.open_count,
            unresolved=len(self.ledger.uncertain()),
        )

    def _quotes(self, sym, quotes):
        info = self.api.call("GET", "exchangeInfo", symbol=sym)
        raw = self.api.call("GET", "ticker/24hr", symbol=sym)
        ts = self.now()
        book = parse_tickers(raw, [sym], ts, max_age_ms=6000)[sym]
        bid, ask = fresh(book, sym, ts)
        real = quotes().get(sym)
        b, a = fresh(real, sym, ts)
        require(
            abs((ask + bid) / (a + b) - 1) <= Decimal("0.003") and abs(real["ts"] - book["ts"]) <= 5000,
            "公开行情与模拟盘价格或时间偏离",
        )
        return info, book

    def test(self, quotes):
        self.tested = False
        self.sync()
        require(self.ready, "模拟账户未开放现货交易权限")
        # Binance /order/test validates signature and filters without entering the matching engine.
        info, book = self._quotes("BTCUSDT", quotes)
        params = limit_order(info, book, "BUY", Decimal("50"))
        params["newClientOrderId"] = "smatD" + digest(encode(["validation", self.now()]))[:27]
        reply = self.api.call("POST", "order/test", **params)
        require(reply == {}, "模拟委托测试响应异常")
        self.tested = True
        return self.status()

    def submit(self, cycle, sym, side, budget, quotes, signal=None):
        require(self.ready and self.tested and self.active(), "未启动官方模拟执行")
        self.sync()
        require(self.ready and self.active(), "模拟委托已停止")
        who = self.who
        info, book = self._quotes(sym, quotes)
        if side == "BUY":
            require(signal and digest(encode(signal)) == cycle["signal"], "模拟委托缺少匹配的模型记录")
            current, _ = candidates(signal, {**quotes(), sym: book}, self.now(), fee=self.fee)
            require(sym in current and current[sym] == budget, "模拟盘口不足以覆盖预期成本")
        params = limit_order(info, book, side, budget)
        qty, px = dec(params["quantity"]), dec(params["price"])
        if side == "BUY":
            require(self.free.get("USDT", ZERO) >= qty * px * (1 + self.fee), "模拟 USDT 可用余额不足")
        else:
            require(self.free.get(sym[:-4], ZERO) >= qty, "模拟币种余额不足")
        cid, _ = self.ledger.intent_id(who, cycle, sym, side)
        params["newClientOrderId"] = cid
        require(self.api.call("POST", "order/test", **params) == {}, "模拟交易规则校验失败")
        sending = []

        def preflight():
            ts = self.now()
            public = quotes().get(sym)
            bid, ask = fresh(book, sym, ts)
            b, a = fresh(public, sym, ts)
            require(
                self.who == who and self.active() and self.ready and self.tested,
                "委托已停止或模拟身份已失效",
            )
            require(
                abs((ask + bid) / (a + b) - 1) <= Decimal("0.003")
                and abs(book["ts"] - public["ts"]) <= 5000,
                "模拟报价偏差超限",
            )
            require(not self.ledger.uncertain(), "仍有待确认模拟委托")
            intent = self.ledger.record(who, cycle, sym, side, ts, qty, px, expected=cid)
            require(intent["id"] == cid, "模拟委托编号不符")
            sending.append(intent)

        try:
            reply = self.api.call("POST", "order", before_send=preflight, **params)
            require(
                sending and reply.get("clientOrderId") == cid and reply.get("symbol") == sym,
                "模拟提交响应待核对",
            )
            return self._recover(sending[0])
        except Exception:
            self.ready = False
            if sending:
                self.ledger.reconcile(sending[0], "UNKNOWN")
                raise DemoError("有待确认模拟订单，已暂停新单。只按原编号查询，不重复提交") from None
            raise

    def step(self, signal, key, quotes):
        require(self.active() and self.tested and self.ready, "请先完成官方模拟账户测试")
        now = self.now()
        cycle = self.ledger.latest(self.who)
        carry = {}
        if cycle and now >= cycle["deadline"]:
            self.sync()
            require(self.active() and self.ready, "模拟账户未就绪")
            for sym, qty in self.ledger.allocation(self.who)[1].items():
                info, book = self._quotes(sym, quotes)
                if not below_minimum(info, book, qty):
                    self.submit(cycle, sym, "SELL", qty, quotes)
                left = self.ledger.allocation(self.who)[1].get(sym, ZERO)
                if left:
                    if not below_minimum(info, book, left):
                        self.ready = False
                        raise DemoError("模拟账户仍有部分成交，请先对账再启动，仅处理剩余数量")
                    carry[sym] = left
            cycle = None
        if cycle is None and signal:
            self.sync()
            require(self.ready and self.active(), "未启用官方模拟")
            cycle = self.ledger.begin(
                self.who, signal, key, self.now(), quotes(), fee=self.fee, carry=carry
            )
        if (
            cycle is not None
            and signal
            and cycle["signal"] == key
            and cycle["started"] <= self.now() < min(cycle["started"] + 120000, cycle["deadline"])
        ):
            # A restart before the intent was recorded may finish the original plan.
            # Any existing ID (including UNKNOWN, EXPIRED or REJECTED) is never resubmitted.
            known = {r["sym"] for r in self.ledger.rows(self.who, cycle["day"]) if r["side"] == "BUY"}
            changed = False
            for sym, amt in json.loads(cycle["details"])["target"].items():
                if sym not in known:
                    self.submit(cycle, sym, "BUY", dec(amt), quotes, signal)
                    changed = True
            if changed:
                self.sync()
        return self.ledger.summary(self.who, quotes(), self.now())
