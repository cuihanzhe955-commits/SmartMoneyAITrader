"""Deterministic exchange clock and Demo transport tests with no network."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts import spot_demo_market as market
from scripts import spot_demo_time as exchange_time
from scripts import spot_demo_wire as wire

BASE_MS = 1_760_000_000_000


@pytest.fixture
def clocks(monkeypatch):
    state = SimpleNamespace(wall=BASE_MS, elapsed_ms=0)

    def advance(wall_ms, elapsed_ms):
        state.wall += wall_ms
        state.elapsed_ms += elapsed_ms

    clock = SimpleNamespace(monotonic=lambda: state.elapsed_ms / 1000)
    alignment = exchange_time.ExchangeTime()
    monkeypatch.setattr(exchange_time, "_wall", lambda: state.wall)
    monkeypatch.setattr(exchange_time, "time", clock)
    monkeypatch.setattr(exchange_time, "EXCHANGE_TIME", alignment)
    monkeypatch.setattr(market, "EXCHANGE_TIME", alignment)
    monkeypatch.setattr(wire, "EXCHANGE_TIME", alignment)
    monkeypatch.setattr(wire, "time", clock)

    def unexpected_connection(*args, **kwargs):
        pytest.fail("unexpected HTTPS connection")

    monkeypatch.setattr(exchange_time.http.client, "HTTPSConnection", unexpected_connection)
    return alignment, advance


def agreeing_probe(host, context):
    return dict(zip(exchange_time.HOSTS, [(30, -3780), (40, -3820)]))[host]


def test_public_time_retries_broken_connection_with_a_fresh_batch_only(clocks, monkeypatch):
    alignment, _ = clocks
    monkeypatch.setattr(exchange_time.ssl, "create_default_context", lambda: object())
    batches = Mock(side_effect=[TimeoutError(), (20, -3000), (30, -3020)])
    monkeypatch.setattr(exchange_time, "_batch", batches)
    assert alignment.refresh() and alignment.ready()
    assert [c.args[0] for c in batches.call_args_list] == [exchange_time.HOSTS[0], *exchange_time.HOSTS]
    assert alignment.snapshot()["offset"] == -3010
    batches.reset_mock()
    batches.side_effect = [ConnectionResetError(), TimeoutError()]
    assert not alignment.refresh() and not alignment.ready()
    assert batches.call_count == 2


@pytest.mark.parametrize("status", [302, 403, 418, 429, 451, 503])
def test_public_clock_rejections_do_not_retry_or_consume_a_partial_body(clocks, monkeypatch, status):
    alignment, _ = clocks
    response = SimpleNamespace(status=status, read=Mock(side_effect=TimeoutError()))
    connection = Mock()
    connection.getresponse.return_value = response
    connect = Mock(return_value=connection)
    monkeypatch.setattr(exchange_time.ssl, "create_default_context", lambda: object())
    monkeypatch.setattr(exchange_time.http.client, "HTTPSConnection", connect)
    assert not alignment.refresh() and not alignment.ready()
    connect.assert_called_once()
    response.read.assert_not_called()
    connection.close.assert_called_once()


def test_two_public_hosts_correct_negative_3800_ms(clocks, monkeypatch):
    alignment, advance = clocks
    context = object()
    offsets = dict(zip(exchange_time.HOSTS, [-3780, -3820]))
    connections = []
    calls = []
    durations = (60, 30, 40)

    class PublicClock:
        def __init__(self, host, port, *, timeout, context):
            self.host, self.port, self.timeout, self.context = host, port, timeout, context
            self.closed = False
            self.durations = iter(durations)
            self.wall = BASE_MS + sum(durations) * len(connections)
            connections.append(self)

        def request(self, method, path, *, headers):
            calls.append((self.host, method, path, headers))

        def getresponse(self):
            duration = next(self.durations)
            stamp = self.wall + duration // 2 + offsets[self.host]
            self.wall += duration
            advance(duration, duration)
            data = json.dumps({"serverTime": stamp}).encode("ascii")
            return SimpleNamespace(status=200, read=lambda limit: data[:limit])

        def close(self):
            self.closed = True

    monkeypatch.setattr(exchange_time.ssl, "create_default_context", lambda: context)
    monkeypatch.setattr(exchange_time.http.client, "HTTPSConnection", PublicClock)
    assert alignment.refresh()
    corrected = BASE_MS + sum(durations) * 2 - 3800
    assert alignment.now() == market.millis() == corrected
    assert alignment.ready()
    assert alignment.snapshot() == {
        "enabled": True,
        "verified": True,
        "offset": -3800,
        "rtt": 30,
        "at": corrected,
    }
    assert [(conn.host, conn.port, conn.timeout, conn.context, conn.closed) for conn in connections] == [
        (host, 443, 5, context, True) for host in exchange_time.HOSTS
    ]
    assert calls == [
        (host, "GET", "/api/v3/time", {"Accept": "application/json"})
        for host in exchange_time.HOSTS
        for _ in durations
    ]


@pytest.mark.parametrize(
    "samples",
    [
        [(30, -3800), (40, -3299)],
        [(30, -10001), (40, -10000)],
        [(-1, -3800), (40, -3800)],
        [(1201, -3800), (40, -3800)],
    ],
    ids=["offset-disagreement", "offset-limit", "negative-rtt", "excessive-rtt"],
)
def test_refresh_rejects_untrustworthy_probes(clocks, samples):
    alignment, _ = clocks
    results = dict(zip(exchange_time.HOSTS, samples))

    assert not alignment.refresh(lambda host, context: results[host])
    assert not alignment.ready()
    assert alignment.now() == BASE_MS
    assert alignment.snapshot() == {
        "enabled": True,
        "verified": False,
        "offset": None,
        "rtt": None,
        "at": None,
    }


@pytest.mark.parametrize(
    "wall_ms, elapsed_ms",
    [
        (exchange_time.TTL_SECONDS * 1000 + 1, exchange_time.TTL_SECONDS * 1000 + 1),
        (1501, 1000),
        (499, 1000),
    ],
    ids=["expired", "wall-jump-forward", "wall-jump-back"],
)
def test_verified_clock_rejects_staleness_and_wall_jumps(clocks, wall_ms, elapsed_ms):
    alignment, advance = clocks
    assert alignment.refresh(agreeing_probe)
    advance(wall_ms, elapsed_ms)
    assert not alignment.ready()
    assert not alignment.snapshot()["verified"]


def test_failed_refresh_retains_offset_and_blocks_private_call(clocks, monkeypatch):
    alignment, _ = clocks
    transport = wire.DemoTransport("synthetic_key_" + "A" * 24, "synthetic_secret_" + "B" * 24)
    send = Mock(return_value={"serverTime": BASE_MS - 3800})
    monkeypatch.setattr(transport, "_send", send)
    assert alignment.refresh(agreeing_probe)

    def unavailable(host, context):
        raise OSError("synthetic timeout")

    assert not alignment.refresh(unavailable)
    assert alignment.now() == BASE_MS - 3800
    assert alignment.snapshot() == {
        "enabled": True,
        "verified": False,
        "offset": -3800,
        "rtt": 40,
        "at": BASE_MS - 3800,
    }
    with pytest.raises(wire.DemoError, match="交易所时间尚未核验"):
        transport.call("GET", "account")
    send.assert_not_called()


def test_private_call_rechecks_alignment_after_public_clock(clocks, monkeypatch):
    alignment, advance = clocks
    transport = wire.DemoTransport("synthetic_key_" + "A" * 24, "synthetic_secret_" + "B" * 24)
    assert alignment.refresh(agreeing_probe)
    last_fresh_ms = exchange_time.TTL_SECONDS * 1000
    advance(last_fresh_ms, last_fresh_ms)

    def public_time(method, url, body, headers):
        advance(1, 1)
        return {"serverTime": BASE_MS + last_fresh_ms - 3800}

    send = Mock(side_effect=public_time)
    monkeypatch.setattr(transport, "_send", send)
    with pytest.raises(wire.DemoError, match="交易所校时已失效"):
        transport.call("GET", "account")
    method, url, body, headers = send.call_args.args
    assert send.call_count == 1
    assert (method, url, body) == ("GET", "/api/v3/time", None)
    assert "X-MBX-APIKEY" not in headers


@pytest.mark.parametrize(
    "wall_ms, elapsed_ms, stamp",
    [
        (40, 40, BASE_MS - 3800 + 20 + 1801),
        (3501, 3501, BASE_MS - 3800 + 1750),
        (1041, 40, BASE_MS - 3800 + 520),
        (40, 40, True),
    ],
    ids=["server-skew", "too-slow", "wall-monotonic-mismatch", "invalid-timestamp"],
)
def test_verified_alignment_cannot_bypass_strict_wire_clock(
    clocks, monkeypatch, wall_ms, elapsed_ms, stamp
):
    alignment, advance = clocks
    transport = wire.DemoTransport()
    assert alignment.refresh(agreeing_probe)

    def public_time(method, url, body, headers):
        assert (method, url, body) == ("GET", "/api/v3/time", None)
        advance(wall_ms, elapsed_ms)
        return {"serverTime": stamp}

    monkeypatch.setattr(transport, "_send", public_time)
    with pytest.raises(wire.DemoError, match="模拟盘时钟不同步或网络延迟过大"):
        transport.clock()


def test_healthy_alignment_still_signs_using_public_clock_stamp(clocks, monkeypatch):
    alignment, advance = clocks
    transport = wire.DemoTransport("synthetic_key_" + "A" * 24, "synthetic_secret_" + "B" * 24)
    assert alignment.refresh(agreeing_probe)
    stamp = BASE_MS - 3800 + 20 + 1800

    def public_time(method, url, body, headers):
        if url == "/api/v3/time":
            advance(40, 40)
            return {"serverTime": stamp}
        return {"balances": []}

    send = Mock(side_effect=public_time)
    monkeypatch.setattr(transport, "_send", send)
    assert transport.call("GET", "account") == {"balances": []}
    public_call, signed_call = send.call_args_list
    assert public_call.args[:3] == ("GET", "/api/v3/time", None)
    method, url, body, headers = signed_call.args
    assert (method, urlsplit(url).path, body) == ("GET", "/api/v3/account", None)
    query = parse_qs(urlsplit(url).query)
    assert query["timestamp"] == [str(stamp)]
    assert query["recvWindow"] == ["5000"]
    assert len(query["signature"][0]) == 64
    assert headers["X-MBX-APIKEY"] == transport._key
