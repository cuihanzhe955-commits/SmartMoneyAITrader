from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pytest

from scripts import spot_shadow_asof as receipts, spot_shadow_watch as watch

ANCHOR = "d" * 64
READ = 400621
LABELS = [("BTC", 0.001, 379000), ("ETH", -0.0003, 391000), ("LTC", 0.0009, 399812)]


def mentor():
    cfg = {
        "block_minutes": 6,
        "finalize_ms": 340000,
        "min_group": 2,
        "loss_bp": 25,
        "temperature": 2,
    }
    result = watch.Mentor({"future_from": 60000}, cfg)
    for sym, _, _ in LABELS:
        result.register(
            dict(
                slot=1,
                symbol=sym,
                source_time=60203,
                sealed_at=62000,
                tcn=0.0001,
                raw=0.0008,
            )
        )
    return result


def capture(tmp_path, rows=LABELS[:2]):
    stream = tmp_path / "availability.jsonl"
    with stream.open("xb") as f:
        state, head = receipts.record(
            mentor(), READ, lambda *_: rows, f, ANCHOR, clock=lambda: READ + 2
        )
    return stream.read_bytes(), state, head


def test_wal_late_commit_cannot_backdate_training_membership(tmp_path):
    db = tmp_path / "synthetic.sqlite"
    f = tmp_path / "receipt.jsonl"
    first = mentor()
    with (
        closing(sqlite3.connect(db)) as writer,
        closing(sqlite3.connect(db)) as observer,
    ):
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA synchronous=FULL")
        writer.execute("CREATE TABLE sample (sym TEXT, y REAL, at INTEGER)")
        writer.executemany("INSERT INTO sample VALUES (?,?,?)", LABELS[:2])
        writer.commit()
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO sample VALUES (?,?,?)", LABELS[2])

        def fetch(slot, limit):
            assert (slot, limit) == (1, 400000)
            return list(
                observer.execute(
                    "SELECT sym,y,at FROM sample WHERE at < ? ORDER BY sym", (limit,)
                )
            )

        with f.open("xb") as log:
            actual, head = receipts.record(
                first, READ, fetch, log, ANCHOR, clock=lambda: READ + 2
            )
        assert first.used == 0 and first.next_slot == 1
        assert actual.used == 1 and actual.next_slot == 7
        assert len(fetch(1, 400000)) == 2
        writer.commit()
        assert len(fetch(1, 400000)) == 3
        later = mentor()
        later.settle(READ, fetch)
        assert watch.mix(later.loss) != watch.mix(actual.loss)
        audited = receipts.replay(first, f.read_bytes(), ANCHOR, head, READ + 3, fetch)
        assert watch.mix(audited.loss) == watch.mix(actual.loss)
        assert audited.used == actual.used
        assert observer.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert b"LTC" not in f.read_bytes() and b"0.0003" not in f.read_bytes()


def test_a_missing_middle_label_is_never_inferred_by_a_time_prefix(tmp_path):
    line, online, head = capture(tmp_path, LABELS[::2])
    replay = receipts.replay(
        mentor(), line, ANCHOR, head, READ + 2, lambda *_: reversed(LABELS)
    )
    assert replay.loss.tolist() == online.loss.tolist()


@pytest.mark.parametrize(
    "corruption",
    ["hash", "short", "anchor", "missing", "value", "stamp", "future", "policy"],
)
def test_fail_closed_on_replay_corruption(tmp_path, corruption):
    line, _, head = capture(tmp_path)
    state = mentor()
    anchor = ANCHOR
    after = list(LABELS)
    publish = READ + 3
    if corruption == "hash":
        head = "0" * 64
    if corruption == "short":
        line = line[:-1]
    if corruption == "anchor":
        anchor = "e" * 64
    if corruption == "missing":
        after.pop(0)
    if corruption == "value":
        after[0] = ("BTC", -0.001, 379000)
    if corruption == "stamp":
        after[0] = ("BTC", 0.001, 379001)
    if corruption == "future":
        publish = READ + 1
    if corruption == "policy":
        state.cfg["temperature"] = 3
    with pytest.raises(ValueError):
        receipts.replay(state, line, anchor, head, publish, lambda *_: after)
    assert state.used == 0 and state.next_slot == 1


def test_repeating_or_dropping_an_entire_receipt_does_not_advance_learning(tmp_path):
    line, after, head = capture(tmp_path)
    with pytest.raises(ValueError):
        receipts.replay(after, line, ANCHOR, head, READ + 10, lambda *_: LABELS)
    message = json.loads(line)
    message["record"]["groups"].append(message["record"]["groups"][0])
    bad = receipts.ds.encode(message)
    with pytest.raises(ValueError, match="update receipt mismatch"):
        receipts.replay(
            mentor(),
            bad + b"\n",
            ANCHOR,
            sha256(bad).hexdigest(),
            READ + 12,
            lambda *_: LABELS,
        )


def test_even_an_empty_group_has_a_verifiable_receipt(tmp_path):
    line, state, head = capture(tmp_path, [])
    assert state.used == 0 and state.next_slot == 7
    later = receipts.replay(mentor(), line, ANCHOR, head, READ + 4, lambda *_: LABELS)
    assert later.used == 0 and later.next_slot == 7


def test_failed_disk_sync_does_not_change_live_state(tmp_path, monkeypatch):
    before = mentor()

    def fail(*_):
        raise OSError("test fsync failure")

    monkeypatch.setattr(watch.os, "fsync", fail)
    with (tmp_path / "receipt").open("xb") as f, pytest.raises(OSError):
        receipts.record(
            before, READ, lambda *_: LABELS, f, ANCHOR, clock=lambda: READ + 1
        )
    assert (
        before.next_slot == 1
        and before.loss.tolist() == [0.0, 0.0, 0.0]
        and before.used == 0
    )


def test_multiple_due_slots_are_one_staged_update_and_no_future_reads(tmp_path):
    now = READ + 360000
    before = mentor()
    with (
        (tmp_path / "late").open("xb") as f,
        pytest.raises(ValueError, match="clock reversal"),
    ):
        receipts.record(
            before,
            now,
            lambda *_: LABELS,
            f,
            ANCHOR,
            clock=iter([now, now + 3, now + 1, now + 5]).__next__,
        )
    assert before.next_slot == 1 and before.used == 0
    with (tmp_path / "good").open("xb") as f:
        updated, head = receipts.record(
            before, now, lambda *_: LABELS, f, ANCHOR, clock=lambda: now + 2
        )
    output = receipts.replay(
        before,
        (tmp_path / "good").read_bytes(),
        ANCHOR,
        head,
        now + 5,
        lambda *_: LABELS,
    )
    assert updated.used == output.used == 1
    assert updated.next_slot == output.next_slot == 13
