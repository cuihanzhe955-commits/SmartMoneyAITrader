"""Failure boundaries for the local learner; never read the scheduled pilot or a trained version."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace

import pytest

from scripts import weekly_learning_stream as stream
from scripts.weekly_learning_cycle import capacity
from scripts.weekly_learning_data import DAY, LOCK, WEEK
from scripts.weekly_learning_model import DeviceBusy
from scripts.weekly_learning_store import Journal
from scripts.weekly_learning_evaluation import interrupt, read_assessment, assessment


def test_wrong_thread_cannot_use_writer(tmp_path):
    pack = {"protocol": LOCK, "decision": "2025-03-02", "previous": None}
    with Journal(tmp_path, LOCK).writer() as j, ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="Writer lock"):
            pool.submit(j.record, pack, {}).result(timeout=5)
        assert not list(j.packs.iterdir())
        key = j.record(pack, {})
        with pytest.raises(RuntimeError, match="Writer lock"):
            pool.submit(j.select, key).result(timeout=5)
        with pytest.raises(ValueError, match="order"):
            j.record(dict(pack, previous=key), {})
        assert j.count == 1 and len(list(j.packs.iterdir())) == 1


def test_gpu_deferral_cannot_seal_or_register_an_untrained_feed(tmp_path, monkeypatch):
    first = date(2026, 9, 27)
    panel = SimpleNamespace(end=first)
    prev = {"decision": str(first-WEEK)}
    def busy(*args):
        raise DeviceBusy("test")
    monkeypatch.setattr(stream, "capacity", busy)
    with pytest.raises(DeviceBusy):
        stream.ingest(panel, {first: "abc"}, {"s": "hash"}, tmp_path, first,
                      "origin", prev, {}, "cuda", lambda _: None, lambda: False)
    assert not (tmp_path/"sources").exists()
    assert Journal(tmp_path, LOCK).count == 0
    assert not list(tmp_path.rglob("*.json"))


def test_feed_receipts_reject_revisions_and_missing_input(tmp_path):
    d = date(2026, 9, 27)
    s = SimpleNamespace(end=d)
    stream.seal_feed(tmp_path, s, {d:"ab"}, {"a":"ok"})
    stream.check_feed(tmp_path, {d:"ab", d+DAY:"bc"}, {"a":"ok", "b":"new"})
    for chain, files in (({d:"revised"}, {"a":"ok"}), ({d:"ab"}, {}), ({d:"ab"}, {"a":"new"})):
        with pytest.raises(ValueError, match="removed or revised"):
            stream.check_feed(tmp_path, chain, files)
    path = next(tmp_path.glob("*.json"))
    path.write_bytes(path.read_bytes().replace(b"ok",b"xx"))
    with pytest.raises(ValueError, match="removed or revised"):
        stream.check_feed(tmp_path, {d:"ab"}, {"a":"xx"})


def test_early_outcome_cannot_reach_accounting():
    d = date(2026, 9, 27)
    panel = SimpleNamespace(end=d+9*DAY)
    with pytest.raises(ValueError, match="immature"):
        stream.settled(panel, {"decision":str(d)}, "k", d+8*DAY, "feed")


def test_bad_report_is_not_a_displayable_result(tmp_path):
    j = SimpleNamespace(root=tmp_path, latest="test")
    assert read_assessment(j) is None
    f = assessment(tmp_path, j.latest)
    f.write_bytes(b'{"development_screen":true}')
    with pytest.raises(ValueError, match="digest"):
        read_assessment(j)
    f.with_suffix(".sha256").write_text("a"*64, encoding="ascii")
    with pytest.raises(ValueError, match="digest"):
        read_assessment(j)


def test_cancel_before_device_probe_or_next_audit_step():
    assert capacity("cuda", lambda: True, lambda _: pytest.fail("unexpected probe")) is None
    with pytest.raises(InterruptedError):
        interrupt(lambda: True)
