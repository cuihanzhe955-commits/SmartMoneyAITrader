"""Frozen transport timings, no socket, clock adjustment, or real authentication."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts import spot_demo_runner as runner
from scripts import spot_demo_time as timing
from scripts import spot_demo_wire as wire

BASE = 1_790_000_000_000


@pytest.fixture
def rig(monkeypatch, tmp_path):
    elapsed = SimpleNamespace(now=BASE, mono=0, samples=[], attempts=[], signed=[])
    clock = timing.ExchangeTime()
    fake = SimpleNamespace(monotonic=lambda: elapsed.mono / 1000)
    monkeypatch.setattr(timing, "time", fake)
    monkeypatch.setattr(timing, "_wall", lambda: elapsed.now)
    monkeypatch.setattr(wire, "time", fake)
    monkeypatch.setattr(wire, "millis", clock.now)
    monkeypatch.setattr(wire, "EXCHANGE_TIME", clock)
    monkeypatch.setattr(runner, "EXCHANGE_TIME", clock)
    assert clock.refresh(lambda *_: (40, 0))
    api = wire.DemoTransport("synthetic-observer-" + "A" * 23, "synthetic-test-" + "B" * 21)
    c = runner.Controller(tmp_path)
    monkeypatch.setattr(c, "active", lambda: True)
    monkeypatch.setattr(c.stop, "wait", Mock(return_value=False))

    def send(method, url, body, headers):
        elapsed.attempts.append((method, urlsplit(url).path))
        if url == "/api/v3/time":
            assert "X-MBX-APIKEY" not in headers
            rtt, at, wall = elapsed.samples.pop(0)
            stamp = elapsed.now + at if type(at) is int else at
            elapsed.mono += rtt
            elapsed.now += wall
            return {"serverTime": stamp}
        assert method == "GET" and urlsplit(url).path == "/api/v3/account"
        p = parse_qs(urlsplit(url).query)
        assert p["recvWindow"] == ["5000"]
        elapsed.signed.append(int(p["timestamp"][0]))
        return {"ok": True}

    monkeypatch.setattr(api, "_send", send)
    session = SimpleNamespace(ledger=SimpleNamespace(uncertain=list), sync=lambda: api.call("GET", "account"))
    try:
        yield elapsed, c, session, api, clock
    finally:
        api.disconnect()


def test_inflight_slow_response_is_discarded_then_only_new_quote_can_sign(rig):
    obs, c, session, _, _ = rig
    obs.samples = [(4900, 2350, 4900), (94, 48, 94)]
    assert c._periodic_sync(session, c.epoch)
    assert obs.attempts == [("GET", "/api/v3/time"), ("GET", "/api/v3/time"), ("GET", "/api/v3/account")]
    assert obs.signed == [BASE + 4948]
    assert c.sync_retries == 1
    c.stop.wait.assert_called_once_with(0.5)
    assert c.last_clock_probe == {
        "at": BASE + 4900,
        "rtt_ms": 4900,
        "offset_ms": -100,
        "age_ms": 2550,
        "reason": "slow_transit",
        "wall_delta_ms": 0,
    }
    c._status(BASE + 4994)
    raw = (c.root / "status.json").read_text("utf8")
    assert "synthetic" not in raw and "signature" not in raw
    assert json.loads(raw)["demo_service"]["last_clock_probe"] == c.last_clock_probe


@pytest.mark.parametrize(
    "rtt,server_offset,wall,expected",
    [
        (4800, -1, 4800, "outside_window"),
        (4800, 0, 4800, "outside_window"),
        (4800, 5900, 4800, "outside_window"),
        (4800, 400, 4800, "outside_window"),
        (8001, 4050, 8001, "outside_window"),
        (4800, 2400, 4901, "outside_window"),
        (4900, 2350, 5910, "wall_jump"),
        (4500, True, 4500, "malformed"),
        (75, 1838, 75, "server_skew"),
    ],
)
def test_rejected_data_cannot_trigger_another_request(rig, rtt, server_offset, wall, expected):
    obs, c, session, _, _ = rig
    obs.samples = [(rtt, server_offset, wall)]
    with pytest.raises(wire.DemoError) as exc:
        c._periodic_sync(session, c.epoch)
    assert exc.value.category == "venue_clock" and exc.value.clock_probe["reason"] == expected
    assert not obs.signed and len(obs.attempts) == 1 and c.sync_retries == 0
    c.stop.wait.assert_not_called()


def test_no_nonperiodic_refresh_even_for_realistic_inflight_delay(rig):
    obs, _c, _session, api, _ = rig
    obs.samples = [(4900, 2350, 4900)] * 3
    before = Mock()
    for method, name, params in [
        ("GET", "account", {}),
        ("GET", "openOrders", {}),
        (
            "POST",
            "order",
            {
                "symbol": "BTCUSDT",
                "side": "BUY",
                "type": "LIMIT",
                "timeInForce": "IOC",
                "quantity": "0.001",
                "price": "40000",
                "newClientOrderId": "smatD" + "a" * 27,
            },
        ),
    ]:
        with pytest.raises(wire.DemoTransitDelay):
            api.call(method, name, before_send=before, **params)
    before.assert_not_called()
    assert obs.attempts == [("GET", "/api/v3/time")] * 3 and not obs.signed


def test_second_delayed_time_never_promotes_or_loops(rig):
    obs, c, session, _, _ = rig
    obs.samples = [(4900, 2350, 4900)] * 2
    with pytest.raises(wire.DemoTransitDelay):
        c._periodic_sync(session, c.epoch)
    assert c.sync_retries == 1 and not obs.signed
    assert obs.attempts == [("GET", "/api/v3/time")] * 2
    c.stop.wait.assert_called_once_with(0.5)


@pytest.mark.parametrize("fault", ["unknown", "pause", "expired", "clock_off", "changed_epoch", "stopped"])
def test_periodic_retry_only_with_continuous_verification_and_idle_ledger(rig, fault):
    obs, c, session, _, clock = rig
    obs.samples = [(4900, 2350, 4900)]
    if fault == "clock_off":
        clock.active = False

    def cancel(seconds):
        assert seconds == 0.5
        if fault == "unknown":
            session.ledger.uncertain = lambda: [object()]
        elif fault == "pause":
            c.halt(cause="manual")
        elif fault == "expired":
            clock.valid = False
        elif fault == "changed_epoch":
            c.epoch += 1
        elif fault == "stopped":
            c.stop.set()
        return False

    c.stop.wait.side_effect = cancel
    if fault in {"pause", "changed_epoch", "stopped"}:
        assert c._periodic_sync(session, c.epoch) is False
    else:
        with pytest.raises(wire.DemoTransitDelay):
            c._periodic_sync(session, c.epoch)
    assert not obs.signed and len(obs.attempts) == 1
    assert c.sync_retries == 0 and not c.armed.is_set()


def test_3500_ms_boundary_still_applies_and_no_less_fresh_signature(rig):
    obs, c, session, _, _ = rig
    obs.samples = [(3500, 1750, 3500)]
    assert c._periodic_sync(session, c.epoch)
    assert obs.signed == [BASE + 1750] and c.sync_retries == 0 and c.last_clock_probe is None


def test_diagnostic_projection_cannot_contain_raw_venue_messages(rig):
    _, c, _, _, _ = rig
    bad = wire.DemoError("sensitive")
    bad.clock_probe = {"reason": "slow_transit", "age_ms": "sensitive", "raw": "sensitive", "at": BASE}
    c._record_clock_probe(bad)
    assert c.last_clock_probe == {"reason": "slow_transit", "at": BASE}
    c._status(BASE)
    assert "sensitive" not in (c.root / "status.json").read_text("utf8")
