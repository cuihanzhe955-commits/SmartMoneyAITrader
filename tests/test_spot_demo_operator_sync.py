"""Deterministic coverage for the disarmed operator account-sync retry."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.spot_demo_runner import EXCHANGE_TIME, Controller
from scripts.spot_demo_wire import DemoError, DemoReadInterrupted, DemoTransitDelay

RETRYABLE = [DemoReadInterrupted, DemoTransitDelay]


@pytest.fixture
def operator_sync(monkeypatch):
    controller = Controller()
    monkeypatch.setattr(controller.stop, "wait", Mock(return_value=False))
    clock = Mock(return_value={"verified": True})
    monkeypatch.setattr(EXCHANGE_TIME, "snapshot", clock)
    ledger = SimpleNamespace(uncertain=Mock(return_value=[]))
    session = SimpleNamespace(sync=Mock(), ledger=ledger)
    return controller, session, clock


def test_operator_sync_success_without_retry_stays_disarmed(operator_sync):
    controller, session, _ = operator_sync

    assert controller._periodic_sync(session, controller.epoch, operator=True) is True

    session.sync.assert_called_once_with()
    controller.stop.wait.assert_not_called()
    assert not controller.armed.is_set()


@pytest.mark.parametrize("error_type", RETRYABLE)
def test_operator_sync_can_retry_while_disarmed(operator_sync, error_type):
    controller, session, _ = operator_sync

    def sync():
        assert not controller.armed.is_set()
        if session.sync.call_count == 1:
            raise error_type("first read failed")

    session.sync.side_effect = sync

    def wait(_seconds):
        assert not controller.armed.is_set()
        return False

    controller.stop.wait.side_effect = wait

    assert controller._periodic_sync(session, controller.epoch, operator=True) is True

    assert session.sync.call_count == 2
    controller.stop.wait.assert_called_once_with(0.5)
    assert not controller.armed.is_set()


@pytest.mark.parametrize("first_error_type", RETRYABLE)
@pytest.mark.parametrize("second_error_type", RETRYABLE)
def test_operator_sync_propagates_second_failure_without_another_retry(
    operator_sync, first_error_type, second_error_type
):
    controller, session, _ = operator_sync
    second_error = second_error_type("second read failed")
    session.sync.side_effect = [first_error_type("first read failed"), second_error]

    with pytest.raises(second_error_type) as raised:
        controller._periodic_sync(session, controller.epoch, operator=True)

    assert raised.value is second_error
    assert session.sync.call_count == 2
    controller.stop.wait.assert_called_once_with(0.5)
    assert not controller.armed.is_set()


@pytest.mark.parametrize("error_type", RETRYABLE)
@pytest.mark.parametrize("guard", ["clock", "truthy_clock", "orders", "armed"])
@pytest.mark.parametrize("during_wait", [False, True])
def test_operator_sync_requires_retry_guards_before_and_after_backoff(
    operator_sync, error_type, guard, during_wait
):
    controller, session, clock = operator_sync
    error = error_type("read failed")

    def invalidate():
        if guard == "clock":
            clock.return_value = {"verified": False}
        elif guard == "truthy_clock":
            clock.return_value = {"verified": 1}
        elif guard == "orders":
            session.ledger.uncertain.return_value = [object()]
        else:
            controller.armed.set()

    def wait(_seconds):
        invalidate()
        return False

    session.sync.side_effect = error
    if during_wait:
        controller.stop.wait.side_effect = wait
    else:
        invalidate()

    with pytest.raises(error_type) as raised:
        controller._periodic_sync(session, controller.epoch, operator=True)

    assert raised.value is error
    session.sync.assert_called_once_with()
    if during_wait:
        controller.stop.wait.assert_called_once_with(0.5)
    else:
        controller.stop.wait.assert_not_called()
    assert controller.armed.is_set() == (guard == "armed")


@pytest.mark.parametrize("reason", ["stop", "epoch"])
@pytest.mark.parametrize("when", ["before_read", "during_read", "during_wait"])
def test_operator_sync_respects_cancellation(operator_sync, reason, when):
    controller, session, _ = operator_sync
    epoch = controller.epoch

    def cancel():
        if reason == "stop":
            controller.stop.set()
        else:
            controller.epoch += 1

    def sync():
        if when == "during_read":
            cancel()
        raise DemoReadInterrupted("read failed")

    def wait(_seconds):
        cancel()
        return controller.stop.is_set()

    session.sync.side_effect = sync
    controller.stop.wait.side_effect = wait
    if when == "before_read":
        cancel()

    assert controller._periodic_sync(session, epoch, operator=True) is False

    if when == "before_read":
        session.sync.assert_not_called()
    else:
        session.sync.assert_called_once_with()
    if when == "during_wait":
        controller.stop.wait.assert_called_once_with(0.5)
    else:
        controller.stop.wait.assert_not_called()
    assert not controller.armed.is_set()


def test_operator_sync_propagates_nonretryable_error(operator_sync):
    controller, session, _ = operator_sync
    error = DemoError("response error")
    session.sync.side_effect = error

    with pytest.raises(DemoError) as raised:
        controller._periodic_sync(session, controller.epoch, operator=True)

    assert raised.value is error
    session.sync.assert_called_once_with()
    controller.stop.wait.assert_not_called()
    assert not controller.armed.is_set()
