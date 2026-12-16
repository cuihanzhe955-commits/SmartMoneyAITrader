import ssl

import pytest

from scripts import spot_next_forward as fg


def mock_clock(monkeypatch):
    pause = []
    events = []
    monkeypatch.setattr(fg.obs.ssl, "create_default_context", object)
    clock = fg.PublicClock(lambda name, **meta: events.append(name), pause.append, lambda: sum(pause))
    return clock, events, pause


def test_recover_on_third_full_public_batch(monkeypatch):
    clock, events, pause = mock_clock(monkeypatch)
    seen = []

    def probe(host, _ctx):
        seen.append(host)
        if len(seen) in {2, 4}:
            raise ssl.SSLEOFError
        return 73, 2

    assert clock.refresh(probe)
    assert seen == list(fg.obs.timing.HOSTS) * 3
    assert events == ["public_interrupted", "public_interrupted", "public_verified"]
    assert pause == [3, 12] and clock.snapshot()["verified"]
    assert not clock.refresh(probe)
    assert len(seen) == 6 and not clock.snapshot()["verified"]
    pause.append(61)
    assert clock.refresh(probe)


@pytest.mark.parametrize("failure", [ValueError, ssl.SSLCertVerificationError])
def test_malformed_or_untrusted_is_not_retried(monkeypatch, failure):
    clock, events, pause = mock_clock(monkeypatch)

    def reject(host, context):
        raise failure()

    assert not clock.refresh(reject)
    assert events == ["quorum_refused"] and not pause and not clock.interrupted


def test_transport_failure_then_clock_disagreement_is_terminal(monkeypatch):
    clock, events, pause = mock_clock(monkeypatch)
    records = iter([None, (10, 0), (10, 501)])

    def probe(host, ctx):
        x = next(records)
        if x is None:
            raise TimeoutError
        return x

    assert not clock.refresh(probe)
    assert events == ["public_interrupted", "quorum_refused"]
    assert pause == [3] and not clock.interrupted and not clock.snapshot()["verified"]


def test_retry_budget_expires_before_decision_or_exit(monkeypatch):
    clock, events, pause = mock_clock(monkeypatch)
    slot = 100_000_000
    clock.grid = (slot,)

    def fail(host, ctx):
        raise TimeoutError

    for gap in [40_000, 7 * fg.obs.M + 47_000]:
        monkeypatch.setattr(clock, "now", lambda dt=gap: slot + dt)
        assert not clock.refresh(fail)
    assert events == ["public_interrupted"] * 2 and not pause


def test_late_recovery_cannot_make_a_prediction(monkeypatch):
    clock, events, pause = mock_clock(monkeypatch)
    slot = 100_000_000
    clock.grid = (slot,)
    monkeypatch.setattr(clock, "now", lambda: slot - 90_000 if not pause else slot + 55_000)

    def fail(host, ctx):
        raise TimeoutError

    assert not clock.refresh(fail)
    assert events == ["public_interrupted"] and pause == [3]


def test_default_preflight_never_publishes_a_signal(monkeypatch, tmp_path):
    monkeypatch.setattr(fg.cfg, "ROOT", tmp_path)
    monkeypatch.setattr(fg.obs, "checked_history", lambda: {"digest": "synthetic"})
    monkeypatch.setattr(fg.obs.model, "load", dict)

    def run_probe(clock, *_):
        clock.active = clock.valid = True
        clock.measured = fg.obs.timing._wall(), fg.time.monotonic()
        return {"assets": 8, "minutes": 916, "clock": {"verified": True}, "scored": False}

    monkeypatch.setattr(fg, "preflight", run_probe)
    monkeypatch.setattr(fg.obs, "observe", lambda *_: pytest.fail("observer started"))
    assert fg.run() == 0
    files = list((tmp_path / "observation").iterdir())
    assert len(files) == 1 and files[0].name.startswith("preflight-")
