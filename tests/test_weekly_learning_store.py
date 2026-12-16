"""weekly_learning_store 的合成单元测试，仅使用 tmp_path。"""
import multiprocessing
from pathlib import Path

import pytest

from scripts import weekly_learning_store as store


def _pack(decision, previous=None, protocol="local", **extra):
    return {"protocol": protocol, "previous": previous, "decision": decision, **extra}


def _lock_worker(root_str, ready, release):
    """子进程入口：持有内核写锁直到父进程通知释放。"""
    with store.exclusive(root_str):
        ready.set()
        release.wait(timeout=10)


def test_no_writes_without_writer_lock(tmp_path):
    journal = store.Journal(tmp_path, "local")
    with pytest.raises(RuntimeError, match="Writer lock required"):
        journal.record(_pack(1), {"step": 1})
    with pytest.raises(RuntimeError, match="Writer lock required"):
        journal.select(None)
    assert journal.count == 0
    assert not (tmp_path / "packs").exists() and not (tmp_path / "events").exists()


def test_kernel_lock_exclusion_and_release_spawn(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    proc = ctx.Process(target=_lock_worker, args=(str(tmp_path), ready, release))
    proc.start()
    try:
        assert ready.wait(timeout=10)
        with pytest.raises(RuntimeError, match="already active"):
            with store.Journal(tmp_path, "local").writer():
                pass
        release.set()
        proc.join(timeout=10)
        assert proc.exitcode == 0
    finally:
        release.set()
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)

    with store.Journal(tmp_path, "local").writer() as journal:
        key = journal.record(_pack(1), {"step": 1})
    assert journal.latest == key


def test_chronology_reload_and_idempotent_pin_follow(tmp_path):
    with store.Journal(tmp_path, "local").writer() as journal:
        k1 = journal.record(_pack(10, weights=[1]), {"loss": 1.0})
        k2 = journal.record(_pack(20, k1, weights=[2]), {"loss": 0.5})
        with pytest.raises(ValueError, match="Wrong pack lineage"):
            journal.record(_pack(30, k1), {"loss": 0.3})
        with pytest.raises(ValueError, match="out of order"):
            journal.record(_pack(20, k2), {"loss": 0.4})

        # 固定到更早版本不逆转 latest 或训练 decision 时钟
        journal.select(k1)
        count_after_pin = journal.count
        journal.select(k1)
        assert journal.count == count_after_pin and (journal.pin, journal.selected, journal.latest) == (k1, k1, k2)

        k3 = journal.record(_pack(30, k2, weights=[3]), {"loss": 0.2})
        assert (journal.pin, journal.selected, journal.latest) == (k1, k1, k3)

    pinned_reload = store.Journal(tmp_path, "local")
    assert (pinned_reload.pin, pinned_reload.selected, pinned_reload.latest) == (k1, k1, k3)

    with pinned_reload.writer() as journal:
        journal.select(None)
        count_after_follow = journal.count
        journal.select(None)
        assert journal.count == count_after_follow and journal.pin is None and journal.selected == k3

    final_reload = store.Journal(tmp_path, "local")
    assert final_reload.pin is None and final_reload.selected == k3
    assert [k for k, _ in final_reload.verified()] == [k1, k2, k3]


def test_corruption_and_broken_event_chain_refused(tmp_path):
    root_a = tmp_path / "pack_corrupt"
    with store.Journal(root_a, "local").writer() as journal:
        k1 = journal.record(_pack(1), {"step": 1})
    (root_a / "packs" / f"{k1}.json").write_bytes(b"{}")
    reloaded = store.Journal(root_a, "local")
    with pytest.raises(ValueError, match="Corrupted model payload"):
        reloaded.load(k1)
    with pytest.raises(ValueError, match="Corrupted model payload"):
        list(reloaded.verified())

    root_b = tmp_path / "event_corrupt"
    with store.Journal(root_b, "local").writer() as journal:
        journal.record(_pack(1), {"step": 1})
    event_file = next((root_b / "events").glob("*.json"))
    event_file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="corrupted journal entry"):
        store.Journal(root_b, "local")

    root_c = tmp_path / "broken_chain"
    (root_c / "events").mkdir(parents=True)
    bad_blob = store.encode({"seq": 1, "parent": "f" * 64, "kind": "follow", "key": None, "protocol": "local"})
    (root_c / "events" / f"00000001-{store.digest(bad_blob)}.json").write_bytes(bad_blob)
    with pytest.raises(ValueError, match="Broken journal lineage"):
        store.Journal(root_c, "local")


def test_event_publish_failure_recovers_orphan_on_retry(tmp_path, monkeypatch):
    pack = _pack(1, weights=[42])
    real_publish = store.publish

    def fail_event_publish(path, raw):
        if Path(path).parent.name == "events":
            raise OSError("injected event publish failure")
        return real_publish(path, raw)

    monkeypatch.setattr(store, "publish", fail_event_publish)
    journal = store.Journal(tmp_path, "local")
    with journal.writer():
        with pytest.raises(OSError, match="injected event publish failure"):
            journal.record(pack, {"step": 1})
    assert journal.count == 0 and journal.latest is None
    orphan_files = list((tmp_path / "packs").glob("*.json"))
    assert len(orphan_files) == 1 and list((tmp_path / "events").glob("*.json")) == []

    monkeypatch.undo()
    with journal.writer():
        key = journal.record(pack, {"step": 1})
    assert key == orphan_files[0].stem and journal.count == 1 and journal.latest == key
    assert list(journal.verified()) == [(key, pack)]
