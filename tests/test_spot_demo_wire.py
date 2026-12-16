"""scripts/spot_demo_wire.py 的纯内存合成单测（不触网、不读真实密钥、不写文件）。"""

import hashlib
import hmac
import http.client
import json
import ssl
from types import SimpleNamespace
from urllib.parse import parse_qs
import pytest
import scripts.spot_demo_wire as wire

FAKE_KEY = "test_demo_key_placeholder_000001"
FAKE_SEC = "test_demo_sec_placeholder_000002"
VALID_CID = "smatD" + "0123456789abcdef0123456789a"
BASE_MS = 1_760_000_000_000


@pytest.fixture
def wire_env(monkeypatch):
    """注入伪造 HTTPSConnection、合成毫秒时钟与单调时钟。"""
    conns, reqs, events, queue, now_ms, mono = [], [], [], [], [BASE_MS], [100.0]

    class DummyResp:
        def __init__(self, status, body, headers=None):
            self.status, self._body, self._headers = status, body, dict(headers or {})

        def read(self, n=-1):
            return self._body if n < 0 else self._body[:n]

        def getheader(self, name, default=""):
            return self._headers.get(name, default)

    class DummyConn:
        def __init__(self, host, port=None, timeout=None, context=None):
            self.host, self.port, self.timeout, self.context, self.closed = (
                host,
                port,
                timeout,
                context,
                False,
            )
            conns.append(self)

        def request(self, method, url, body=None, headers=None):
            events.append(f"req:{url.split('?', 1)[0]}")
            reqs.append((method, url, body, dict(headers or {})))

        def getresponse(self):
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def close(self):
            self.closed = True

    def push(status, payload, headers=None):
        queue.append(
            DummyResp(
                status,
                payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8"),
                headers,
            )
        )

    monkeypatch.setattr(http.client, "HTTPSConnection", DummyConn)
    monkeypatch.setattr(wire, "millis", lambda: now_ms[0])
    monkeypatch.setattr(wire, "time", SimpleNamespace(monotonic=lambda: mono[0]))
    return SimpleNamespace(
        conns=conns, reqs=reqs, events=events, queue=queue, now_ms=now_ms, mono=mono, push=push
    )


def test_quiet_connection_is_renewed_before_next_probe_without_resending(wire_env):
    transport = wire.DemoTransport()
    for advance in (0, 1, 60):
        wire_env.mono[0] += advance
        wire_env.push(200, {"serverTime": BASE_MS})
        assert transport.call("GET", "time") == {"serverTime": BASE_MS}
    assert len(wire_env.reqs) == 3
    assert len(wire_env.conns) == 2 and wire_env.conns[0].closed
    transport.disconnect()
    assert wire_env.conns[1].closed


def _assert_hmac(req, method, path, expected_ts):
    got_method, url, body, headers = req
    assert got_method == method and headers.get("X-MBX-APIKEY") == FAKE_KEY
    if method == "GET":
        assert url.startswith(f"/api/v3/{path}?") and body is None
        payload = url.split("?", 1)[1]
    else:
        assert url == f"/api/v3/{path}" and isinstance(body, bytes)
        assert headers.get("Content-Type") == "application/x-www-form-urlencoded"
        payload = body.decode("ascii")
    raw, sig = payload.rsplit("&signature=", 1)
    assert sig == hmac.new(FAKE_SEC.encode("ascii"), raw.encode("ascii"), hashlib.sha256).hexdigest()
    qs = parse_qs(raw, strict_parsing=True)
    assert qs["timestamp"] == [str(expected_ts)] and qs["recvWindow"] == ["5000"]


def test_allowlist_and_nonce_cid_syntax():
    """验证公开/签名路径白名单与 smatD 客户端订单号精确语法。"""
    order = {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "type": "LIMIT",
        "timeInForce": "IOC",
        "quantity": "0.1",
        "price": "100.5",
        "newClientOrderId": VALID_CID,
    }
    for req in [
        ("GET", "time", {}),
        ("GET", "exchangeInfo", {"symbol": "BTCUSDT"}),
        ("GET", "ticker/24hr", {"symbol": "BTCUSDT"}),
    ]:
        assert wire.verify_request(*req) is False
    for req in [
        ("GET", "account", {}),
        ("GET", "openOrders", {}),
        ("GET", "myTrades", {"symbol": "BTCUSDT", "orderId": 1, "limit": 1000}),
        ("GET", "order", {"symbol": "BTCUSDT", "origClientOrderId": VALID_CID}),
        ("POST", "order/test", dict(order)),
        ("POST", "order", dict(order)),
    ]:
        assert wire.verify_request(*req) is True
    for bad in [
        ("POST", "time", {}),
        ("GET", "time", {"x": 1}),
        ("DELETE", "order", {}),
        ("GET", "exchangeInfo", {"symbol": "FAKEUSDT"}),
        ("GET", "klines", {"symbol": "BTCUSDT"}),
        ("GET", "myTrades", {"symbol": "BTCUSDT", "orderId": True, "limit": 1000}),
    ]:
        with pytest.raises(wire.DemoError):
            wire.verify_request(*bad)
    for bad_cid in [
        "smatD" + "A" * 27,
        "smatX" + "0" * 27,
        "smatD" + "0" * 26,
        "smatD" + "0" * 28,
        "smatD" + "g" * 27,
    ]:
        with pytest.raises(wire.DemoError):
            wire.verify_request("GET", "order", {"symbol": "BTCUSDT", "origClientOrderId": bad_cid})
        with pytest.raises(wire.DemoError):
            wire.verify_request("POST", "order/test", {**order, "newClientOrderId": bad_cid})


def test_privacy_and_no_private_without_key(wire_env):
    """无密钥拒绝私有请求且不建连；公开请求不带密钥并锁定唯一 Demo 主机。"""
    for bad_pair in [("short", FAKE_SEC), (FAKE_KEY, None)]:
        with pytest.raises(wire.DemoError):
            wire.DemoTransport(*bad_pair)
    t = wire.DemoTransport()
    with pytest.raises(wire.DemoError):
        t.call("GET", "account")
    assert wire_env.conns == [] and wire_env.reqs == []
    wire_env.push(200, {"serverTime": BASE_MS})
    assert t.call("GET", "time") == {"serverTime": BASE_MS}
    c = wire_env.conns[0]
    assert (c.host, c.port, c.timeout) == ("demo-api.binance.com", 443, 8) and isinstance(
        c.context, ssl.SSLContext
    )
    assert wire_env.reqs[0][1] == "/api/v3/time" and "X-MBX-APIKEY" not in wire_env.reqs[0][3]


def test_hmac_get_and_post_uses_mock_timestamp(wire_env):
    """验证 GET 与 POST 签名均使用真实 mock 时间戳与精确 HMAC-SHA256。"""
    t = wire.DemoTransport(FAKE_KEY, FAKE_SEC)
    wire_env.push(200, {"serverTime": BASE_MS})
    wire_env.push(200, {"balances": []})
    assert t.call("GET", "account") == {"balances": []}
    _assert_hmac(wire_env.reqs[-1], "GET", "account", BASE_MS)
    wire_env.now_ms[0] = BASE_MS + 500
    wire_env.push(200, {"serverTime": BASE_MS + 500})
    wire_env.push(200, {"orderId": 1})
    assert t.call(
        "POST",
        "order/test",
        symbol="BTCUSDT",
        side="SELL",
        type="LIMIT",
        timeInForce="IOC",
        quantity="0.25",
        price="42000.5",
        newClientOrderId=VALID_CID,
    ) == {"orderId": 1}
    _assert_hmac(wire_env.reqs[-1], "POST", "order/test", BASE_MS + 500)


def test_redirect_refused_and_clock_skew_refusal(wire_env):
    """拒绝 3xx 重定向且不跟随；服务端时钟偏差超过 1800ms 拒绝后续签名请求。"""
    t = wire.DemoTransport(FAKE_KEY, FAKE_SEC)
    wire_env.push(302, b"", {"Location": "https://evil.example/redirect"})
    with pytest.raises(wire.DemoError):
        t.call("GET", "time")
    assert len(wire_env.reqs) == 1 and wire_env.conns[0].closed
    wire_env.push(200, {"serverTime": BASE_MS + 1801})
    with pytest.raises(wire.DemoError):
        t.call("GET", "account")
    assert len(wire_env.reqs) == 2 and wire_env.reqs[-1][1] == "/api/v3/time"


def test_order_requires_before_send_invariant(wire_env):
    """正式下单强制校验 before_send 且在发送 POST order 前执行。"""
    t = wire.DemoTransport(FAKE_KEY, FAKE_SEC)
    params = dict(
        symbol="BTCUSDT",
        side="BUY",
        type="LIMIT",
        timeInForce="IOC",
        quantity="0.1",
        price="50000",
        newClientOrderId=VALID_CID,
    )
    wire_env.push(200, {"serverTime": BASE_MS})
    with pytest.raises(wire.DemoError):
        t.call("POST", "order", **params)
    assert all(url != "/api/v3/order" for _, url, _, _ in wire_env.reqs)
    wire_env.push(200, {"serverTime": BASE_MS})
    wire_env.push(200, {"orderId": 99})
    assert t.call("POST", "order", before_send=lambda: wire_env.events.append("before_send"), **params) == {
        "orderId": 99
    }
    assert wire_env.events[-2:] == ["before_send", "req:/api/v3/order"]


def test_redaction_429_backoff_503_no_retry_and_disconnect(wire_env):
    """验证错误/头/异常脱敏、503 不自动重试、429 冷却退避及 disconnect 清理密钥。"""
    t = wire.DemoTransport(FAKE_KEY, FAKE_SEC)
    wire_env.push(400, {"code": -1022, "msg": "RAW_BODY_LEAK"}, {"X-Debug": "RAW_HDR_LEAK"})
    with pytest.raises(wire.DemoError) as e400:
        t.call("GET", "time")
    assert e400.value.code == -1022 and all(
        s not in str(e400.value) for s in ("RAW_BODY_LEAK", "RAW_HDR_LEAK", FAKE_KEY, FAKE_SEC)
    )
    wire_env.queue.append(OSError("RAW_EXC_LEAK"))
    with pytest.raises(wire.DemoError) as e_exc:
        t.call("GET", "time")
    assert e_exc.value.__cause__ is None and "RAW_EXC_LEAK" not in str(e_exc.value)
    n_before = len(wire_env.reqs)
    wire_env.push(503, {"code": -1007, "msg": "RAW_503"})
    with pytest.raises(wire.DemoError) as e503:
        t.call("GET", "time")
    assert e503.value.code == -1007 and len(wire_env.reqs) == n_before + 1 and wire_env.conns[-1].closed
    wire_env.push(200, {"serverTime": BASE_MS})
    assert t.call("GET", "time") == {"serverTime": BASE_MS}
    active_conn = wire_env.conns[-1]
    assert not active_conn.closed
    t.disconnect()
    assert active_conn.closed and t._conn is None and t._key is None and len(t._secret) == 0
    with pytest.raises(wire.DemoError):
        t.call("GET", "account")
    wire_env.push(429, b"rate", {"Retry-After": "75"})
    with pytest.raises(wire.DemoError):
        t.call("GET", "time")
    assert t.backoff == wire_env.mono[0] + 75 and wire_env.conns[-1].closed
    reqs_at_429 = len(wire_env.reqs)
    with pytest.raises(wire.DemoError):
        t.call("GET", "time")
    assert len(wire_env.reqs) == reqs_at_429
