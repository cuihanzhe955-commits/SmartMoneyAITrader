"""Synthetic coverage for bounded clock reads and TLS interruption handling."""

import json
import ssl
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from scripts import spot_demo_runner as runner
from scripts import spot_demo_time as exchange_time
from scripts import spot_demo_wire as wire

BASE_MS = 1_760_000_000_000
TIME_URL = "/api/v3/time"
ORDER_FIELDS = {
    "symbol": "BTCUSDT",
    "side": "BUY",
    "type": "LIMIT",
    "timeInForce": "IOC",
    "quantity": "0.001",
    "price": "50000",
    "newClientOrderId": "smatD" + "a" * 27,
}


@pytest.fixture
def fake_clock(monkeypatch):
    clock = SimpleNamespace(wall=BASE_MS, elapsed=0)

    def advance(wall_ms, elapsed_ms):
        clock.wall += wall_ms
        clock.elapsed += elapsed_ms

    def wall():
        return clock.wall

    def monotonic():
        return clock.elapsed / 1000

    monkeypatch.setattr(exchange_time, "_wall", wall)
    monkeypatch.setattr(exchange_time, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(wire, "millis", wall)
    monkeypatch.setattr(wire, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(wire, "EXCHANGE_TIME", SimpleNamespace(ready=lambda: True))
    return clock, advance


@pytest.fixture
def public_https(monkeypatch, fake_clock):
    clock, advance = fake_clock
    context = object()
    host = exchange_time.HOSTS[0]

    def install(*batches):
        connections = []

        def public_response(samples):
            sample = next(samples)
            if isinstance(sample, Exception):
                raise sample
            if isinstance(sample, int):
                return SimpleNamespace(status=sample, read=Mock(side_effect=ssl.SSLEOFError()))
            rtt, offset = sample
            stamp = clock.wall + rtt // 2 + offset
            advance(rtt, rtt)
            return SimpleNamespace(
                status=200, read=Mock(return_value=json.dumps({"serverTime": stamp}).encode("ascii"))
            )

        for batch in batches:
            connection = Mock(spec_set=["request", "getresponse", "close"])
            samples = iter(batch)
            connection.getresponse.side_effect = lambda samples=samples: public_response(samples)
            connections.append(connection)

        connect = Mock(side_effect=connections)
        monkeypatch.setattr(exchange_time.http.client, "HTTPSConnection", connect)
        return host, context, connect, connections

    return install


def assert_public_requests(connection, count):
    assert (
        connection.request.call_args_list
        == [call("GET", TIME_URL, headers={"Accept": "application/json"})] * count
    )
    connection.close.assert_called_once_with()


@pytest.mark.parametrize(
    "samples,expected,count",
    [
        ([(80, 800), (20, 110), (30, 120)], (20, 110), 3),
        ([(1200, 100), (1300, 900), (20, 110)], (20, 110), 3),
        ([(20, 100), (30, 600), (40, 105)], (20, 100), 3),
        ([(1300, 900), (40, 100), (1300, 900), (20, 110)], (20, 110), 4),
        ([(1300, 900), (1400, 900), (40, 100), (1300, 900), (20, 110)], (20, 110), 5),
    ],
    ids=["fastest-two", "inclusive-1200-ms", "inclusive-500-ms", "one-extra", "two-extra"],
)
def test_public_clock_uses_fastest_valid_pair(public_https, samples, expected, count):
    host, context, connect, (connection,) = public_https(samples)

    assert exchange_time._batch(host, context) == expected

    connect.assert_called_once()
    assert_public_requests(connection, count)


@pytest.mark.parametrize(
    "samples,count",
    [
        ([(1300, 100), (1400, 100), (40, 100), (1300, 100), (1400, 100), (20, 100)], 5),
        ([(20, 100), (30, 601), (40, 105), (10, 100), (15, 105)], 3),
        ([(1300, 100), (1400, 100), (20, 100), (30, 601), (10, 100)], 4),
    ],
    ids=["no-quorum-after-five", "fastest-pair-disagrees", "extended-pair-disagrees"],
)
def test_public_clock_rejects_without_fishing_for_a_pair(public_https, samples, count):
    host, context, connect, (connection,) = public_https(samples)

    with pytest.raises(ValueError):
        exchange_time._batch(host, context)

    connect.assert_called_once()
    assert_public_requests(connection, count)


@pytest.mark.parametrize("retry_fails", [False, True], ids=["fresh-batch", "only-one-retry"])
def test_public_clock_ssl_eof_discards_batch_and_retries_once(public_https, retry_fails):
    first = [(10, 5000), ssl.SSLEOFError("first interruption")]
    second_eof = ssl.SSLEOFError("second interruption")
    second = [second_eof] if retry_fails else [(20, 100), (30, 110), (40, 105)]
    host, context, connect, (first_conn, second_conn) = public_https(first, second)

    if retry_fails:
        with pytest.raises(ssl.SSLEOFError) as raised:
            exchange_time._sample(host, context)
        assert raised.value is second_eof
    else:
        assert exchange_time._sample(host, context) == (20, 100)

    assert connect.call_count == 2
    assert_public_requests(first_conn, 2)
    assert_public_requests(second_conn, 1 if retry_fails else 3)


@pytest.mark.parametrize(
    "failure,expected",
    [
        (ssl.SSLCertVerificationError(), ssl.SSLCertVerificationError),
        (ssl.SSLError(), ssl.SSLError),
        (302, ValueError),
        (429, ValueError),
    ],
    ids=["certificate", "generic-tls", "redirect", "rate-limit"],
)
def test_public_clock_does_not_retry_other_tls_or_http_failures(public_https, failure, expected):
    host, context, connect, (connection,) = public_https([(20, 100), failure])

    with pytest.raises(expected):
        exchange_time._sample(host, context)

    connect.assert_called_once()
    assert_public_requests(connection, 2)


@pytest.fixture
def demo_https(monkeypatch, fake_clock):
    connection = Mock(spec_set=["request", "getresponse", "close"])
    connect = Mock(return_value=connection)
    monkeypatch.setattr(wire.http.client, "HTTPSConnection", connect)
    monkeypatch.setattr(wire.ssl, "create_default_context", lambda: object())
    return connection, connect


@pytest.mark.parametrize(
    "method,path,error,expected",
    [
        ("GET", "time", ssl.SSLEOFError(), wire.DemoReadInterrupted),
        ("GET", "account?timestamp=0", ssl.SSLEOFError(), wire.DemoReadInterrupted),
        ("GET", "openOrders?timestamp=0", ssl.SSLEOFError(), wire.DemoReadInterrupted),
        ("GET", "myTrades?timestamp=0", ssl.SSLEOFError(), wire.DemoError),
        ("GET", "order?timestamp=0", ssl.SSLEOFError(), wire.DemoError),
        ("GET", "time", ssl.SSLCertVerificationError(), wire.DemoError),
        ("GET", "account?timestamp=0", ssl.SSLError(), wire.DemoError),
        ("POST", "order/test", ssl.SSLEOFError(), wire.DemoError),
        ("POST", "order", ssl.SSLEOFError(), wire.DemoError),
    ],
)
def test_demo_send_classifies_tls_eof_only_for_the_allowed_reads(
    demo_https, method, path, error, expected
):
    connection, connect = demo_https
    connection.getresponse.side_effect = error
    transport = wire.DemoTransport()
    url = f"/api/v3/{path}"

    with pytest.raises(wire.DemoError) as raised:
        transport._send(method, url, None, {})

    assert type(raised.value) is expected
    connection.request.assert_called_once_with(method, url, None, {})
    connection.close.assert_called_once_with()
    connect.assert_called_once()


@pytest.mark.parametrize("status", [200, 302, 403, 418, 429, 451, 503])
def test_demo_send_does_not_reclassify_http_rejections_on_tls_eof(demo_https, status):
    connection, connect = demo_https
    read = Mock(side_effect=ssl.SSLEOFError())
    connection.getresponse.return_value = SimpleNamespace(
        status=status, getheader=lambda *args: "60", read=read
    )
    transport = wire.DemoTransport()
    url = "/api/v3/account?timestamp=0"

    with pytest.raises(wire.DemoError) as raised:
        transport._send("GET", url, None, {})

    expected = wire.DemoReadInterrupted if status == 200 else wire.DemoError
    assert type(raised.value) is expected
    if status in {302, 403, 418, 429, 451}:
        read.assert_not_called()
    else:
        read.assert_called_once()
    connection.request.assert_called_once_with("GET", url, None, {})
    connection.close.assert_called_once_with()
    connect.assert_called_once()


@pytest.mark.parametrize(
    "wall_ms,rtt,stamp,retryable",
    [
        (4000, 4000, BASE_MS + 3920, True),
        (40, 40, True, False),
        (1041, 40, BASE_MS + 520, False),
        (4000, 4000, BASE_MS - 2000, False),
    ],
    ids=["slow-but-fresh", "invalid-type", "wall-jump", "slow-and-stale"],
)
@pytest.mark.parametrize("method,name", [("GET", "account"), ("POST", "order")])
def test_rejected_demo_clock_never_signs_or_sends_private_request(
    fake_clock, monkeypatch, method, name, wall_ms, rtt, stamp, retryable
):
    _, advance = fake_clock
    transport = wire.DemoTransport("synthetic_key_" + "A" * 24, "synthetic_secret_" + "B" * 24)
    before_send = Mock()
    sign = Mock()
    monkeypatch.setattr(wire.hmac, "new", sign)

    def public_time(sent_method, url, body, headers):
        assert (sent_method, url, body) == ("GET", TIME_URL, None)
        assert "X-MBX-APIKEY" not in headers
        advance(wall_ms, rtt)
        return {"serverTime": stamp}

    send = Mock(side_effect=public_time)
    monkeypatch.setattr(transport, "_send", send)
    fields = ORDER_FIELDS if method == "POST" else {}

    with pytest.raises(wire.DemoError) as raised:
        transport.call(method, name, before_send=before_send, **fields)

    assert isinstance(raised.value, wire.DemoReadInterrupted) is retryable
    send.assert_called_once()
    sign.assert_not_called()
    before_send.assert_not_called()


def test_periodic_sync_replaces_a_discarded_time_sample_before_signing(fake_clock, monkeypatch):
    clock, advance = fake_clock
    c = runner.Controller()
    monkeypatch.setattr(c, "active", lambda: True)
    monkeypatch.setattr(c.stop, "wait", Mock(return_value=False))
    api = wire.DemoTransport("synthetic_key_" + "A" * 24, "synthetic_secret_" + "B" * 24)
    requests = []

    def send(method, url, body, headers):
        assert method == "GET" and body is None
        requests.append(url.split("?", 1)[0])
        if url == TIME_URL:
            assert "X-MBX-APIKEY" not in headers
            duration = 4000 if len(requests) == 1 else 96
            advance(duration, duration)
            return {"serverTime": clock.wall - 48}
        assert len(requests) == 3 and url.startswith("/api/v3/account?")
        assert "timestamp=" + str(BASE_MS + 4048) in url
        assert "X-MBX-APIKEY" in headers
        return {"ok": True}

    monkeypatch.setattr(api, "_send", send)
    session = SimpleNamespace(
        ledger=SimpleNamespace(uncertain=list), sync=lambda: api.call("GET", "account")
    )
    assert c._periodic_sync(session, c.epoch)
    assert requests == [TIME_URL, TIME_URL, "/api/v3/account"]
    assert c.sync_retries == 1
    c.stop.wait.assert_called_once_with(0.5)
    api.disconnect()


@pytest.mark.parametrize("name", ["order", "order/test"])
def test_demo_signed_post_is_never_retried_after_tls_eof(demo_https, name):
    connection, connect = demo_https
    clock_body = json.dumps({"serverTime": BASE_MS}).encode("ascii")
    connection.getresponse.side_effect = [
        SimpleNamespace(status=200, read=Mock(return_value=clock_body)),
        ssl.SSLEOFError(),
    ]
    transport = wire.DemoTransport("synthetic_key_" + "A" * 24, "synthetic_secret_" + "B" * 24)
    before_send = Mock()

    with pytest.raises(wire.DemoError) as raised:
        transport.call("POST", name, before_send=before_send, **ORDER_FIELDS)

    assert type(raised.value) is wire.DemoError
    assert [request.args[:2] for request in connection.request.call_args_list] == [
        ("GET", TIME_URL),
        ("POST", f"/api/v3/{name}"),
    ]
    before_send.assert_called_once_with()
    connection.close.assert_called_once_with()
    connect.assert_called_once()
