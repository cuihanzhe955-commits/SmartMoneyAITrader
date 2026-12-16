"""Controller 隔离性与安全边界的纯合成测试。"""

import json
from threading import Event
from types import SimpleNamespace

import pytest

import scripts.spot_demo_runner as sr
from scripts.spot_demo_ledger import DemoError
from scripts.spot_demo_market import SPAN, SYMBOLS


def _clock(monkeypatch, now_ms=1_791_000_000_000, mono_s=100.0):
    clk = [now_ms, mono_s]
    monkeypatch.setattr(sr, "millis", lambda: clk[0])
    monkeypatch.setattr(sr, "time", SimpleNamespace(monotonic=lambda: clk[1]))
    return clk


def _quote(sym="BTCUSDT", ts=1_791_000_000_000):
    return {
        "symbol": sym,
        "ts": ts,
        "bid": "50000",
        "ask": "50010",
        "bid_qty": "2",
        "ask_qty": "2",
        "quote_volume": "2000000",
    }


def test_quote_ordering_and_day_rollover(tmp_path, monkeypatch):
    """验证报价单调时序过滤、来源白名单与 UTC 跨日信号失效。"""
    clk = _clock(monkeypatch)
    c = sr.Controller(tmp_path)
    assert "BTCUSDT" in SYMBOLS

    c.accept(_quote("BADUSDT", clk[0]), "WebSocket")
    c.accept(_quote("BTCUSDT", clk[0]), "FIX")
    assert c.quotes() == {} and c.snapshot()["ticks"] == 0
    c.accept(_quote("BTCUSDT", clk[0]), "WebSocket")
    c.accept(_quote("BTCUSDT", clk[0] - 1), "REST")
    assert c.quotes()["BTCUSDT"]["ts"] == clk[0] and c.snapshot()["ticks"] == 1
    c.accept(_quote("BTCUSDT", clk[0] + 1), "REST")
    assert c.quotes()["BTCUSDT"]["ts"] == clk[0] + 1 and c.snapshot()["feed"] == "REST"
    c.stop.set()
    c.accept(_quote("BTCUSDT", clk[0] + 2), "WebSocket")
    assert c.quotes()["BTCUSDT"]["ts"] == clk[0] + 1
    c.signal, c.key = {"decision": str(sr.utc_day(clk[0]))}, "k1"
    assert c.today(clk[0]) == (c.signal, "k1") and c.today(clk[0] + SPAN) == (None, None)


def test_clock_jump_unarms_and_clears_state(tmp_path, monkeypatch):
    """验证时钟跳变立即撤防并清空行情/模型状态，锚点过期使 active 失效。"""
    clk = _clock(monkeypatch, mono_s=10.0)
    c = sr.Controller(tmp_path)
    assert c._clock(clk[0], clk[1]) is True
    c.accept(_quote("BTCUSDT", clk[0]), "WebSocket")
    c.signal, c.key = {"decision": str(sr.utc_day(clk[0]))}, "k1"
    c.armed.set()
    assert c.active() is True

    clk[0] += 20_000
    clk[1] += 0.1
    assert c._clock(clk[0], clk[1]) is False
    snap = c.snapshot()
    assert not snap["armed"] and not c.active()
    assert snap["quotes"] == {} and snap["weekly"] == {}
    assert snap["feed"] == "等待重新同步" and c.wake.is_set()

    assert c._clock(clk[0] + 1000, clk[1] + 1.0) is True
    c.armed.set()
    clk[0] += 6000
    clk[1] += 6.0
    assert c.active() is False


def test_controller_isolation_guards_and_shutdown(tmp_path, monkeypatch):
    """验证启动隔离、并发写锁、匿名心跳、人工解锁门禁及安全停机。"""
    clk = _clock(monkeypatch, mono_s=50.0)
    stream_ev, learn_ev, status_ev, idle_ev = Event(), Event(), Event(), Event()
    allow_transport, sessions = [False], []

    class FakeTransport:
        def __init__(self, key=None, secret=None):
            assert allow_transport[0], "启动或未授权时禁止构造账户传输"

    class FakeSession:
        def __init__(self, transport, ledger, active_fn):
            self.ready = self.tested = self.disconnected = False
            self.who = "demo.test"
            sessions.append(self)

        def sync(self):
            self.ready = True

        def test(self, quotes_fn):
            self.tested = True

        def step(self, signal, key, quotes_fn):
            pass

        def disconnect(self):
            self.disconnected = True

        def status(self):
            return {
                "connected": True,
                "ready": self.ready,
                "tested": self.tested,
                "free": 100.0,
                "open": 0,
                "unresolved": 0,
            }

    def fake_market(stop, on_tick, notice):
        stream_ev.set()
        stop.wait()

    def fake_refresh(day, info, cancel):
        learn_ev.set()
        return {"decision": str(day)}, "k1", {"day": str(day)}

    monkeypatch.setattr(sr, "market_loop", fake_market)
    monkeypatch.setattr(sr, "sync", lambda stopped=None: {"end": str(sr.utc_day(clk[0])), "sha": "s1"})
    monkeypatch.setattr(sr, "refresh_model", fake_refresh)
    monkeypatch.setattr(
        sr,
        "Tape",
        lambda root: SimpleNamespace(
            update=lambda q, s, n: None, snapshot=lambda: {"totals": {"scored": 0}}, close=lambda: None
        ),
    )
    monkeypatch.setattr(sr, "paper", lambda ledger, who, sig, key, quotes, ts: {"count": 0})
    monkeypatch.setattr(sr, "DemoTransport", FakeTransport)
    monkeypatch.setattr(sr, "DemoSession", FakeSession)

    c = sr.Controller(tmp_path)
    orig_status, orig_get = c._status, c.requests.get
    c._status = lambda now: (orig_status(now), status_ev.set())

    def tracked_get(*a, **kw):
        with c.guard:
            if not c.state["busy"] and c.requests.empty():
                idle_ev.set()
        return orig_get(*a, **kw)

    c.requests.get = tracked_get

    def send(name, pair=None):
        with c.guard:
            idle_ev.clear()
            ok = c.request(name, pair)
        if ok:
            assert idle_ev.wait(3)
        return ok

    c.start()
    try:
        assert stream_ev.wait(3) and learn_ev.wait(3) and status_ev.wait(3)
        assert len(c.threads) == 4 and all(t.is_alive() for t in c.threads)
        snap = c.snapshot()
        assert not snap["armed"] and snap["account"] == sr.NO_ACCOUNT and not c.active()
        assert not c.request("sync") and not c.request("test") and not c.request("arm")

        with pytest.raises(DemoError):
            c.start()
        with pytest.raises(RuntimeError, match="writer is already active"):
            sr.Controller(tmp_path).start()

        hb = json.loads((tmp_path / "status.json").read_text("utf-8"))
        assert hb["running"] is True and hb["seen"] == 0 and {"account", "book", "trades"}.isdisjoint(hb)

        allow_transport[0] = True
        creds = ("TESTKEY_" + "A" * 24, "TESTSEC_" + "B" * 24)
        assert send("connect", creds)
        snap = c.snapshot()
        assert (
            snap["account"]["connected"] and snap["account"]["ready"] and not snap["account"]["tested"]
        )
        status_txt = (tmp_path / "status.json").read_text("utf-8")
        assert creds[0] not in json.dumps(snap) and creds[1] not in json.dumps(snap)
        assert creds[0] not in status_txt and creds[1] not in status_txt
        assert not send("arm") and not c.snapshot()["armed"]

        assert send("test") and c.snapshot()["account"]["tested"]
        with c.guard:
            c.signal = {"decision": str(sr.utc_day(clk[0] + SPAN))}
        assert send("arm") and not c.snapshot()["armed"] and not c.snapshot()["account"]["ready"]

        with c.guard:
            c.signal = {"decision": str(sr.utc_day(clk[0]))}
        c.accept(_quote("BTCUSDT", clk[0]), "WebSocket")
        assert send("sync") and send("arm")
        assert c.snapshot()["armed"] and c.active()
        assert c.request("pause") and not c.snapshot()["armed"]
    finally:
        c.close()

    assert not c.started and c.stop.is_set() and all(not t.is_alive() for t in c.threads)
    assert sessions and sessions[-1].disconnected
    assert json.loads((tmp_path / "status.json").read_text("utf-8"))["running"] is False


def test_daily_handoff_waits_for_exchange_close_and_skips_wrong_day(tmp_path, monkeypatch):
    from datetime import timedelta

    c = sr.Controller(tmp_path)
    clk = _clock(monkeypatch)
    day = sr.utc_day(clk[0])
    yesterday = day - timedelta(days=1)
    c.signal, c.key = {"decision": str(yesterday)}, "old"
    submitted, waited = [], []
    dates = iter([str(yesterday), str(day)])

    def sync(*, stopped):
        return {"end": next(dates), "sha": "actual"}

    def fake_wait(seconds):
        waited.append(seconds)
        assert not c.today(clk[0])[0]
        if len(waited) > 1:
            c.stop.set()

    def model_request(d, info, stop):
        submitted.append((d, info["end"]))
        c.stop.set()
        return {"decision": str(d)}, "new", {"day": str(d)}

    monkeypatch.setattr(sr, "sync", sync)
    monkeypatch.setattr(sr, "refresh_model", model_request)
    monkeypatch.setattr(c.stop, "wait", fake_wait)
    c._learn()
    assert waited == [10]
    assert submitted == [(day, str(day))]
    assert c.today(clk[0]) == ({"decision": str(day)}, "new")
    assert c.today(clk[0] + SPAN) == (None, None)


def test_clock_jump_during_recalculation_cannot_publish_previous_signal(tmp_path, monkeypatch):
    c = sr.Controller(tmp_path)
    clk = _clock(monkeypatch)
    c._clock(*clk)

    def fake_refresh(day, info, stop):
        clk[0] += SPAN
        assert not c._clock(*clk)
        c.stop.set()
        return {"decision": str(day)}, "stale", {"day": str(day)}

    monkeypatch.setattr(sr, "sync", lambda stopped: {"end": str(sr.utc_day(clk[0]))})
    monkeypatch.setattr(sr, "refresh_model", fake_refresh)
    c._learn()
    assert c.signal is None and c.key is None and not c.snapshot()["weekly"]
    assert not c.active()


def test_demo_heartbeat_requires_execution_progress_and_recent_sync(tmp_path, monkeypatch):
    now, mono = _clock(monkeypatch)
    c = sr.Controller(tmp_path)
    c._clock(now, mono)
    c.state["account"].update(connected=True, ready=True, tested=True, free="76543.21")
    c.state["book"] = {"inventory": {"PRIVATE": "123"}, "cash": "321"}
    c.state["checked_at"] = now

    def health():
        c._status(now)
        text = (tmp_path / "status.json").read_text("utf-8")
        assert all(secret not in text for secret in ("76543.21", "PRIVATE", "raw_error", "sensitive-id"))
        return json.loads(text)["demo_service"]

    assert health()["phase"] == "idle"
    c.armed.set()
    assert health()["phase"] == "starting"
    c.last_demo_step = now
    assert health()["phase"] == "running"
    c.last_demo_step = now - 30001
    assert health()["phase"] == "unconfirmed"
    c.last_demo_step = now
    c.state["checked_at"] = now - 90001
    assert health()["phase"] == "unconfirmed"
    c.halt("raw_error", cause="sensitive-id")
    assert health()["last_halt"] == "other"
    c.request("pause")
    assert health()["phase"] == "paused" and health()["last_halt"] == "manual"
    c.begin_close()
    assert health()["phase"] == "closed" and health()["last_halt"] == "shutdown"


def test_first_execution_halt_survives_later_unrelated_outages(tmp_path):
    c = sr.Controller(tmp_path)
    c.armed.set()
    c.halt("sensitive-a", cause="slow_time_read")
    assert not c.armed.is_set()
    c.halt("sensitive-b", cause="clock_check")
    c._status(sr.millis())
    doc = (tmp_path / "status.json").read_text("utf8")
    service = json.loads(doc)["demo_service"]
    assert service["phase"] == "paused"
    assert service["execution_halt"] == "slow_time_read"
    assert service["last_halt"] == "clock_check"
    assert "sensitive" not in doc
    c.armed.set()
    c.halt("sensitive-d", cause="sensitive-c")
    assert c.snapshot()["demo_service"]["execution_halt"] == "other"


def test_local_service_fault_cannot_look_like_active_demo(tmp_path, monkeypatch):
    now, mono = _clock(monkeypatch)
    c = sr.Controller(tmp_path)
    c._clock(now, mono)
    c.armed.set()
    c.last_demo_step = now
    c.state["checked_at"] = now

    def broken():
        raise ValueError("private exception")

    c._serve("模拟账户", broken)
    c._status(now)
    hb = json.loads((tmp_path / "status.json").read_text("utf8"))
    assert hb["running"] and hb["demo_service"]["phase"] == "fault"
    assert not c.active() and hb["demo_service"]["last_halt"] == "service"
    assert "private exception" not in str(hb)
