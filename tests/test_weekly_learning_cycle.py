from types import SimpleNamespace

import pytest

from scripts import weekly_learning_cycle as cycle
from scripts.weekly_learning_data import D0, LOCK, WEEK, mature, schedule
from scripts.weekly_learning_model import DeviceBusy
from scripts.weekly_learning_store import Journal


def _make_pack(d, previous, source, fingerprint, *, latest_bar=None, allowed=True):
    train, dates = schedule(d)
    bar = latest_bar or mature(train[-1])
    targets = {"half": {"a": 0.5, "b": 0.5}, "ai": {"a": 0.75, "b": 0.25}}
    return {
        "protocol": LOCK, "mode": "replay_historical", "previous": previous,
        "engine": fingerprint, "source": source, "decision": str(d),
        "model": {"dates": len(train), "last_decision": str(train[-1]), "latest_bar": str(bar)},
        "calibration": {
            "start": str(dates[0]), "last_decision": str(dates[-1]),
            "last_observation": str(mature(dates[-1])), "allowed": allowed, "reason": "ok",
        },
        "forecasts": [
            {"group": g, "decision": str(d), "cutoff": str(d - 2 * cycle.DAY), "targets": targets}
            for g in range(4)
        ],
    }


def _patch_cycle(monkeypatch, calls=None, cancel_on=None):
    spec = {"data_sha": "synthetic-source"}
    monkeypatch.setattr(cycle, "protocol", lambda: spec)
    monkeypatch.setattr(cycle, "device_for", lambda req: (req if req != "auto" else "cpu", "ok"))

    def fake_trial(panel, d, _spec, previous, _device, source, fingerprint):
        if calls is not None:
            calls.append(d)
            if cancel_on is not None and len(calls) >= cancel_on["at"]:
                cancel_on["flag"] = True
        return _make_pack(d, previous, source, fingerprint), {"seconds": 0.01, "observations": 40}

    monkeypatch.setattr(cycle, "trial", fake_trial)
    return spec


def test_advance_idempotent_limit_cancel_pin_and_bounds(tmp_path, monkeypatch):
    calls, events = [], []
    spec = _patch_cycle(monkeypatch, calls=calls)
    root = tmp_path / "versions"
    panel = SimpleNamespace(end=D0 + 4 * WEEK)

    r1 = cycle.advance(panel, D0, requested="cpu", root=root, emit=events.append)
    assert r1["new"] == 1 and r1["total"] == 1 and not r1["stopped"]
    assert r1["latest"] == r1["selected"] and len(events) == 1
    k0 = r1["latest"]

    r_noop = cycle.advance(panel, D0, requested="cpu", root=root, emit=events.append)
    assert r_noop["new"] == 0 and r_noop["total"] == 1 and r_noop["latest"] == k0
    assert len(calls) == 1

    r_lim = cycle.advance(panel, D0 + 3 * WEEK, requested="cpu", root=root, limit=1)
    assert r_lim["new"] == 1 and r_lim["total"] == 2
    k1 = r_lim["latest"]
    assert k1 != k0

    cancel = {"at": 3, "flag": False}
    _patch_cycle(monkeypatch, calls=calls, cancel_on=cancel)
    r_can = cycle.advance(panel, D0 + 3 * WEEK, requested="cpu", root=root, cancelled=lambda: cancel["flag"])
    assert r_can == {
        "new": 0, "total": 2, "latest": k1, "selected": k1, "stopped": True, "mode": "replay_historical",
    }

    _patch_cycle(monkeypatch, calls=calls)
    r_res = cycle.advance(panel, D0 + 2 * WEEK, requested="cpu", root=root)
    assert r_res["new"] == 1 and r_res["total"] == 3
    k2 = r_res["latest"]
    assert [p["decision"] for _, p in cycle.history(Journal(root, LOCK), spec)] == [
        str(D0), str(D0 + WEEK), str(D0 + 2 * WEEK),
    ]

    assert cycle.pin(k0, root=root) == k0
    journal = Journal(root, LOCK)
    assert journal.selected == k0 and journal.latest == k2
    assert [k for k, _ in cycle.history(journal, spec)] == [k0, k1, k2]

    r_next = cycle.advance(panel, D0 + 3 * WEEK, requested="cpu", root=root)
    assert r_next["new"] == 1 and r_next["total"] == 4
    assert r_next["selected"] == k0 and r_next["latest"] != k2
    assert Journal(root, LOCK).load(r_next["latest"])["previous"] == k2

    with pytest.raises(ValueError):
        cycle.advance(panel, panel.end + WEEK, requested="cpu", root=root)


def test_history_rejects_source_and_embargo_mismatch(tmp_path, monkeypatch):
    spec = _patch_cycle(monkeypatch)
    root = tmp_path / "versions"
    panel = SimpleNamespace(end=D0 + WEEK)
    cycle.advance(panel, D0, requested="cpu", root=root)

    with pytest.raises(ValueError):
        list(cycle.history(Journal(root, LOCK), {"data_sha": "wrong-source"}))

    bad_root = tmp_path / "bad_embargo"
    _, dates = schedule(D0)
    bad_pack = _make_pack(D0, None, spec["data_sha"], cycle.engine(), latest_bar=dates[0] - 8 * cycle.DAY)
    with Journal(bad_root, LOCK).writer() as journal:
        journal.record(bad_pack, {"seconds": 0.01, "observations": 40, "capacity": "ok"})
    with pytest.raises(ValueError):
        list(cycle.history(Journal(bad_root, LOCK), spec))


def test_capacity_retry_success_and_cancellation(monkeypatch):
    sleeps, events, state = [], [], {"now": 0.0, "stop": False}
    monkeypatch.setattr(cycle.time, "monotonic", lambda: state["now"])

    def fake_sleep(dt):
        sleeps.append(dt)
        state["now"] += dt
        if state.get("cancel_after_sleep"):
            state["stop"] = True

    monkeypatch.setattr(cycle.time, "sleep", fake_sleep)
    attempts = iter([DeviceBusy("hot"), DeviceBusy("busy"), ("cuda", "65 C | 10% | 4096 MiB free")])

    def fake_device(requested):
        assert requested == "cuda"
        item = next(attempts)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(cycle, "device_for", fake_device)
    assert cycle.capacity("cuda", lambda: False, events.append) == ("cuda", "65 C | 10% | 4096 MiB free")
    assert sleeps == [0.25, 0.5]
    assert events == [{"waiting": "cuda", "capacity": "hot"}]

    sleeps.clear()
    events.clear()
    state["cancel_after_sleep"] = True
    monkeypatch.setattr(cycle, "device_for", lambda _req: (_ for _ in ()).throw(DeviceBusy("full")))
    assert cycle.capacity("cuda", lambda: state["stop"], events.append) is None
    assert sleeps == [0.25]
    assert events == [{"waiting": "cuda", "capacity": "full"}]
