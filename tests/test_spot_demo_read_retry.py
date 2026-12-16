"""Synthetic coverage for Spot Demo read interruption and bounded recovery."""

import http.client
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.spot_demo_runner import Controller
from scripts.spot_demo_wire import DemoError, DemoReadInterrupted, DemoTransport


@pytest.fixture
def send_once(monkeypatch):
    connection = Mock(spec_set=["request", "getresponse", "close"])
    open_connection = Mock(return_value=connection)
    monkeypatch.setattr(http.client, "HTTPSConnection", open_connection)

    def send(method, url, response, expected_error):
        if isinstance(response, http.client.IncompleteRead):
            connection.getresponse.return_value = SimpleNamespace(
                status=200, read=Mock(side_effect=response)
            )
        elif isinstance(response, BaseException):
            connection.getresponse.side_effect = response
        else:
            connection.getresponse.return_value = response
        transport = DemoTransport()

        with pytest.raises(DemoError) as raised:
            transport._send(method, url, None, {})

        assert type(raised.value) is expected_error
        connection.request.assert_called_once_with(method, url, None, {})
        connection.close.assert_called_once_with()
        open_connection.assert_called_once()

    return send


@pytest.mark.parametrize("path", ["time", "account?timestamp=0", "openOrders?timestamp=0"])
@pytest.mark.parametrize("error", [TimeoutError(), ConnectionError(), http.client.IncompleteRead(b"{")])
def test_transport_classifies_only_allowed_read_interruptions(send_once, path, error):
    send_once("GET", f"/api/v3/{path}", error, DemoReadInterrupted)


@pytest.mark.parametrize(
    ("method", "path", "error"),
    [
        ("POST", "order", TimeoutError()),
        ("POST", "order/test", ConnectionError()),
        ("GET", "order?timestamp=0", http.client.IncompleteRead(b"{")),
        ("GET", "myTrades?timestamp=0", TimeoutError()),
        ("GET", "time", OSError()),
    ],
)
def test_transport_does_not_reclassify_other_requests_or_errors(send_once, method, path, error):
    send_once(method, f"/api/v3/{path}", error, DemoError)


@pytest.mark.parametrize(("status", "body"), [(503, b'{"code":-1007}'), (200, b"{")])
def test_transport_does_not_reclassify_http_error_or_malformed_data(send_once, status, body):
    response = SimpleNamespace(status=status, read=lambda _limit: body)
    send_once("GET", "/api/v3/time", response, DemoError)


@pytest.mark.parametrize("status", [302, 403, 418, 429, 451, 503])
def test_partial_http_failure_never_becomes_retryable(send_once, status):
    response = SimpleNamespace(
        status=status,
        getheader=lambda *args: "60",
        read=Mock(side_effect=http.client.IncompleteRead(b"")),
    )
    send_once("GET", "/api/v3/account?timestamp=0", response, DemoError)


@pytest.fixture
def periodic_sync(monkeypatch):
    controller = Controller()
    monkeypatch.setattr(controller, "active", Mock(return_value=True))
    monkeypatch.setattr(controller.stop, "wait", Mock(return_value=False))
    ledger = SimpleNamespace(uncertain=Mock(return_value=[]))
    session = SimpleNamespace(sync=Mock(return_value=None), ledger=ledger)
    return controller, session


def test_periodic_sync_success_does_not_wait(periodic_sync):
    controller, session = periodic_sync
    assert controller._periodic_sync(session, controller.epoch) is True
    session.sync.assert_called_once_with()
    controller.stop.wait.assert_not_called()


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_periodic_sync_retries_an_interruption_once(periodic_sync, retry_succeeds):
    controller, session = periodic_sync
    second_error = DemoReadInterrupted("second interruption")
    session.sync.side_effect = [
        DemoReadInterrupted("first interruption"),
        None if retry_succeeds else second_error,
    ]

    if retry_succeeds:
        assert controller._periodic_sync(session, controller.epoch) is True
    else:
        with pytest.raises(DemoReadInterrupted) as raised:
            controller._periodic_sync(session, controller.epoch)
        assert raised.value is second_error

    assert session.sync.call_count == 2
    controller.stop.wait.assert_called_once_with(0.5)


def test_periodic_sync_propagates_nontransient_error_without_retry(periodic_sync):
    controller, session = periodic_sync
    error = DemoError("response error")
    session.sync.side_effect = error

    with pytest.raises(DemoError) as raised:
        controller._periodic_sync(session, controller.epoch)

    assert raised.value is error
    session.sync.assert_called_once_with()
    controller.stop.wait.assert_not_called()


@pytest.mark.parametrize("during_wait", [False, True])
@pytest.mark.parametrize("invalidate", ["epoch", "stop", "active", "ledger"])
def test_periodic_sync_checks_guards_before_and_after_wait(periodic_sync, during_wait, invalidate):
    controller, session = periodic_sync
    error = DemoReadInterrupted("read interruption")
    epoch = controller.epoch

    def invalidate_guard():
        if invalidate == "epoch":
            controller.epoch += 1
        elif invalidate == "stop":
            controller.stop.set()
        elif invalidate == "active":
            controller.active.return_value = False
        else:
            session.ledger.uncertain.return_value = [object()]

    def sync():
        if not during_wait:
            invalidate_guard()
        raise error

    def wait(_seconds):
        assert during_wait
        invalidate_guard()
        return controller.stop.is_set()

    session.sync.side_effect = sync
    controller.stop.wait.side_effect = wait

    if invalidate in ("epoch", "stop"):
        assert controller._periodic_sync(session, epoch) is False
    else:
        with pytest.raises(DemoReadInterrupted) as raised:
            controller._periodic_sync(session, epoch)
        assert raised.value is error

    session.sync.assert_called_once_with()
    if during_wait:
        controller.stop.wait.assert_called_once_with(0.5)
    else:
        controller.stop.wait.assert_not_called()
