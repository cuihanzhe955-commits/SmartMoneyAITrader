"""Cross-process isolation and a synthetic six-week run through both independent parsers."""
import json
import multiprocessing
import os

import pytest

from scripts import weekly_pilot_cycle as entry
from test_weekly_spot_audit import DAY, DUE, END, FIRST, HOUR, _audit, _through, pilot


def _hold_lock(folder, ready, release):
    with entry.exclusive(folder):
        ready.set()
        if not release.wait(timeout=60):
            raise TimeoutError("lock fixture release")


def test_windows_spawn_exclusion_and_crash_releases_only_owned_lock(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    owner = ctx.Process(target=_hold_lock, args=(tmp_path, ready, release))
    owner.start()
    try:
        assert ready.wait(timeout=30)
        with pytest.raises(OSError):
            with entry.exclusive(tmp_path):
                pytest.fail("second process entered the evidence writer")
        owner.terminate()
        owner.join(timeout=15)
        assert owner.exitcode is not None and owner.exitcode != 0
        with entry.exclusive(tmp_path):
            assert (tmp_path / ".cycle.lock").is_file()
    finally:
        if owner.is_alive():
            release.set()
            owner.join(timeout=5)
        if owner.is_alive():
            owner.terminate()
            owner.join(timeout=10)
        owner.close()


def test_full_paper_cycle_uses_only_preclose_archives_and_verifies_real_packets(pilot, monkeypatch):
    root = pilot.folder.parent
    observer = entry.observer
    clock = [observer.bound(FIRST - DAY) + 3 * HOUR]
    _through(pilot, FIRST - 2 * DAY)
    calls = []
    save = observer.write_once

    def fake_fetch(folder, symbols, first, last):
        assert folder == pilot.folder / "market"
        assert symbols == pilot.plan["assets"]
        assert first == FIRST - 87 * DAY
        today = clock[0].date()
        assert last == (END - DAY if today == END else today - 3 * DAY)
        calls.append(today)
        _through(pilot, last + DAY)

    def save_in_fixture(path, payload):
        assert path.parent == pilot.folder
        save(path, payload)
        stamp = clock[0].timestamp()
        os.utime(path, (stamp, stamp))

    def inspect(path):
        assert path == root
        return _audit(pilot, clock[0])

    monkeypatch.setattr(entry.independent, "inspect", inspect)
    monkeypatch.setattr(observer, "approved", lambda p: (
        pilot.plan, {"model": pilot.model, "summary": pilot.historical}))
    monkeypatch.setattr(observer, "fetch", fake_fetch)
    monkeypatch.setattr(observer, "now", lambda: clock[0])
    monkeypatch.setattr(observer, "write_once", save_in_fixture)
    assert entry.cycle(root, observe=True)["status"] == "WAITING"
    assert not calls
    for index, day in enumerate(DUE, start=1):
        clock[0] = observer.bound(day) + 3 * HOUR
        report = entry.cycle(root, observe=True)
        assert report["observed"] == index and report["primary_passed"] is None
        assert report["archives"] == 170 + 14 * (index - 1)
        assert report["status"] == "OBSERVING"
        assert not (pilot.folder / "final.json").exists()
        assert entry.cycle(root, observe=True) == report
        assert calls == list(DUE[:index])
    clock[0] = observer.bound(END) + 3 * HOUR
    result = entry.cycle(root, observe=True)
    assert result["status"] == "VERIFIED" and result["primary_passed"] is True
    assert result["archives"] == 258
    final = json.loads((pilot.folder / "final.json").read_bytes())
    for arm, scenarios in result["cases"].items():
        for cost, row in scenarios.items():
            assert row["net_usdt"] == pytest.approx(final["cases"][arm][cost]["net_usdt"])
    assert entry.cycle(root, observe=True) == result
    assert calls == [*DUE, END]
