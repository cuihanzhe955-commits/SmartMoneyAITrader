"""spot_demo_market.market_loop 离线流式行情单元测试。"""

import json
import sys
from types import ModuleType, SimpleNamespace
import pytest

import scripts.spot_demo_market as market

NOW_MS = 1_760_000_000_000


class FakeStop:
    """确定性停止标志，记录退避等待而不执行真实休眠。"""

    def __init__(self, stop_after_waits=None):
        self._stopped, self.waits, self._limit = False, [], stop_after_waits

    def is_set(self):
        return self._stopped

    def set(self):
        self._stopped = True

    def wait(self, timeout):
        self.waits.append(timeout)
        if self._limit is not None and len(self.waits) >= self._limit:
            self._stopped = True
        return self._stopped


def _install_fake_ws(monkeypatch, handler):
    """通过 sys.modules 注入合成 websockets.sync.client 模块。"""
    ws_mod, sync_mod = ModuleType("websockets"), ModuleType("websockets.sync")
    ws_mod.__path__, sync_mod.__path__ = [], []
    client_mod = ModuleType("websockets.sync.client")
    client_mod.connect = handler
    ws_mod.sync, sync_mod.client = sync_mod, client_mod
    for name, mod in (
        ("websockets", ws_mod),
        ("websockets.sync", sync_mod),
        ("websockets.sync.client", client_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def _stream_msg(symbol, now_ms=NOW_MS, **overrides):
    """构造 Binance @ticker 组合流载荷。"""
    data = {
        "e": "24hrTicker",
        "E": now_ms,
        "s": symbol,
        "b": "100.0",
        "a": "100.5",
        "B": "2.0",
        "A": "3.0",
        "c": "100.2",
        "q": "50000.0",
        "C": now_ms,
    }
    data.update(overrides)
    return json.dumps({"stream": f"{symbol.lower()}@ticker", "data": data})


def test_stream_discards_malformed_and_stale_keeps_valid_pair(monkeypatch):
    """异常或过期报价被舍弃后，同一连接上的其他合法交易对仍正常接收。"""
    monkeypatch.setattr(market, "millis", lambda: NOW_MS)
    monkeypatch.setattr(market, "ticker_batch", lambda: pytest.fail("合法流不应触发 REST"))
    stop, connect_calls, ticks, notices = FakeStop(stop_after_waits=1), [], [], []
    events = iter(
        [
            _stream_msg("BTCUSDT", b="0"),
            _stream_msg("LTCUSDT", E=NOW_MS - 25_000, C=NOW_MS - 25_000),
            _stream_msg("ETHUSDT"),
        ]
    )

    class FakeSock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def recv(self, timeout=None):
            return next(events)

    def fake_connect(url, **kwargs):
        connect_calls.append(url)
        return FakeSock()

    _install_fake_ws(monkeypatch, fake_connect)
    monkeypatch.setattr(market, "ticker_batch", lambda: pytest.fail("不应触发批量回退"))

    def on_tick(quote, source):
        ticks.append((quote["symbol"], source, quote["last"]))
        stop.set()

    market.market_loop(stop, on_tick, notices.append)
    assert len(connect_calls) == 1
    assert ticks == [("ETHUSDT", "WebSocket", 100.2)]
    assert notices == ["BTCUSDT 报价未通过校验，已舍弃", "LTCUSDT 报价未通过校验，已舍弃"]
    assert stop.waits == []


def test_reconnect_rest_batch_fallback_and_bounded_delay(monkeypatch):
    """断连后回退到模拟 ticker_batch，且退避延迟受 60 秒上限约束。"""
    stop, batch_calls, ticks, notices = FakeStop(stop_after_waits=4), 0, [], []

    def fake_connect(url, **kwargs):
        raise OSError("simulated disconnect")

    def fake_batch():
        nonlocal batch_calls
        batch_calls += 1
        if batch_calls == 2:
            raise market.FeedError("rate limited", wait=45)
        return {"BTCUSDT": {"symbol": "BTCUSDT", "last": 100.2 + batch_calls}}

    _install_fake_ws(monkeypatch, fake_connect)
    monkeypatch.setattr(market, "ticker_batch", fake_batch)
    market.market_loop(stop, lambda q, src: ticks.append((q["symbol"], src)), notices.append)

    assert batch_calls == 4
    assert ticks == [("BTCUSDT", "REST")] * 3
    assert stop.waits == [2, 45, 60, 60]
    assert "公开行情不可用，成交已暂停" in notices
    assert notices.count("正在尝试币安批量报价") == 4


@pytest.mark.parametrize("status_code", [403, 451, 429])
def test_access_refusal_stops_without_bypass(monkeypatch, status_code):
    """收到 403/451/429 拒绝或限流响应时立即停止，不重连也不回退绕过。"""
    stop, connect_calls, ticks, notices = FakeStop(stop_after_waits=1), 0, [], []

    def fake_connect(url, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        exc = RuntimeError(f"HTTP {status_code}")
        exc.response = SimpleNamespace(status_code=status_code)
        raise exc

    _install_fake_ws(monkeypatch, fake_connect)
    monkeypatch.setattr(market, "ticker_batch", lambda: pytest.fail("拒绝访问时禁止回退"))
    market.market_loop(stop, lambda q, src: ticks.append((q, src)), notices.append)

    assert connect_calls == 1
    assert ticks == []
    assert stop.waits == []
    assert notices == ["交易所拒绝或限制行情订阅，请核实资格与频率"]
