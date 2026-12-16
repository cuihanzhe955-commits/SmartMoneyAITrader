"""Recompute forecasts against a deliberately tiny, fully local study."""

import json
import sqlite3
from contextlib import closing

import pytest

from scripts import spot_demo_feedback as fb
from scripts import spot_demo_feedback_report as audit
from scripts.spot_demo_feedback_capture import manifest

START = 1797172000000
END = START + 301000
SYM = "BTCUSDT"


def at(t, *, enter=False):
    s = t - 400
    price = 100 if enter else 102
    return {
        "requested": t,
        "seen": t + 200,
        "fee": 0.001,
        "forecasts": {
            SYM: {"slot": s // 60000, "time": s, "event": s - 100, "trained": 17, "predicted": 0.008}
        }
        if enter
        else {},
        "books": {
            SYM: {
                "bid": price,
                "ask": price + 0.025,
                "ts": t,
                "bid_qty": 1,
                "ask_qty": 1,
                "quote_volume": 5000000,
            }
        },
        "last_check": t - 5000,
    }


def save(path, records):
    path.write_bytes(b"".join((json.dumps(item) + "\n").encode() for item in records))


@pytest.fixture()
def recorded(tmp_path):
    path = tmp_path / "frames.jsonl"
    start = START - 1000
    frames = [at(START, enter=True), at(END)]
    study = fb.Study()
    entries = [{"spec": manifest(start, 1)}]
    entries.extend({"frame": f, "issued": study.step(f)} for f in frames)
    entries.append(
        {
            "end": {
                "counts": {"frames": 2},
                "learning": dict(study.counts),
                "pending": 0,
                "stopped": None,
                "at": END + 200,
            }
        }
    )
    save(path, entries)
    with closing(sqlite3.connect(tmp_path / "public-5m.sqlite3")) as c, c:
        c.execute("CREATE TABLE obs(sym,slot,time,event,trained,predicted)")
        p = frames[0]["forecasts"][SYM]
        c.execute("INSERT INTO obs VALUES(?,?,?,?,?,?)", (SYM, p["slot"], p["time"], p["event"], 17, 0.008))
    with closing(sqlite3.connect(tmp_path / "simulated.sqlite3")) as c, c:
        c.executescript("""
        CREATE TABLE cycles(owner,started,deadline);
        CREATE TABLE intents(owner,sym,side,ts,qty,px,status,evidence);
        """)
        c.execute("INSERT INTO cycles VALUES(?,?,?)", ("demo.not-shared", start, END + 300))
    return path, entries


def test_local_finish_only_collects_remaining_horizon(recorded, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import spot_demo_feedback_finish as finish

    folder = tmp_path / "fixed"
    folder.mkdir()
    path, records = recorded
    second = records[2]["frame"]
    path = folder / path.name
    save(path, records[:2])
    before = path.read_bytes()
    clock = SimpleNamespace(now=lambda: END, ready=lambda: True)
    monkeypatch.setattr(finish.obs, "health", lambda r, t: (11, t))
    calls = []

    def last(c, r, pid, cutoff):
        calls.append((pid, cutoff))
        return second

    monkeypatch.setattr(finish.obs, "frame", last)
    assert finish.remainder(path, 99, clock) == path
    saved = finish.remainder(path, 11, clock)
    assert path.read_bytes() == before
    assert saved != path and saved.read_bytes().startswith(before)
    assert calls == [(11, START - 1000 + 60000)]
    summary = audit.report(saved, root=tmp_path)
    assert summary["capture"]["complete"] and summary["counts"]["scored"] == 1
    assert "不能计作账户利润" in finish.brief(summary)
    assert finish.remainder(saved, 11, clock) == saved


def test_user_pause_does_not_start_a_new_run(recorded, monkeypatch):
    from types import SimpleNamespace

    from scripts import spot_demo_feedback_finish as finish

    file, records = recorded
    save(file, records[:2])

    def pause(*args):
        raise finish.obs.StopCapture("inactive")

    monkeypatch.setattr(finish.obs, "health", pause)
    with pytest.raises(finish.obs.StopCapture):
        finish.remainder(file, 123, SimpleNamespace(now=lambda: END))
    assert not file.with_name("continuation.jsonl").exists()


def test_report_does_not_turn_a_profitable_quote_into_pnl(recorded, tmp_path):
    path, _ = recorded
    r = audit.report(path, root=tmp_path)
    assert r["capture"]["complete"]
    assert r["counts"]["updates"] == r["all"]["n"] == 1
    assert r["all"]["positive_quote_n"] == 1
    assert r["all"]["models"]["raw"]["signal_n"] == 1
    assert r["all"]["models"]["calibrated"]["signal_n"] == 0
    assert r["receipts_independent_of_quotes"]["intents"] == 0
    assert r["strategy_pnl_from_quotes"] is None
    assert not r["trading_promotion"]
    assert "not-shared" not in json.dumps(r)
    assert r["source"]["missing_entry"] == 0
    assert set(r["blocks_5m"]["mae_ex_best_against_flat_bp"].values()) == {None}


@pytest.mark.parametrize(
    "bad", ["gain", "code", "counts", "cutoff", "sync", "stamp", "second_end", "duplicate", "exit"]
)
def test_reject_altered_or_impossible_evidence(recorded, bad):
    path, records = recorded
    if bad == "gain":
        records[1]["issued"][0]["gain"] = 1
    if bad == "code":
        records[0]["spec"]["code"] = "00"
    if bad == "counts":
        records[-1]["end"]["pending"] = 1
    if bad == "cutoff":
        records[0]["spec"]["cutoff"] += 1
    if bad == "sync":
        records[1]["frame"]["last_check"] += 999999
    if bad == "stamp":
        records[1]["frame"]["seen"] -= 500
    if bad == "second_end":
        records.append(records[-1])
    if bad == "duplicate":
        records.insert(2, records[1])
    if bad == "exit":
        records[2]["frame"]["books"][SYM]["ts"] -= 2000
    save(path, records)
    with pytest.raises(ValueError):
        audit.audit(path)


def test_unfinished_run_never_proves_completion(recorded):
    path, records = recorded
    save(path, records[:-1])
    with pytest.raises(ValueError):
        audit.audit(path)
    _, _, meta = audit.audit(path, partial=True)
    assert not meta["complete"] and not meta["ended"]
    records[-1]["end"]["stopped"] = "inactive"
    save(path, records)
    _, _, meta = audit.audit(path)
    assert not meta["complete"] and meta["ended"]


def test_cross_checks_original_prediction_not_retrospective_labels(recorded, tmp_path):
    path, _ = recorded
    with closing(sqlite3.connect(tmp_path / "public-5m.sqlite3")) as db, db:
        db.execute("UPDATE obs SET predicted=-0.01")
    with pytest.raises(ValueError, match="source prediction"):
        audit.report(path, root=tmp_path)


def test_remove_best_common_interval_not_individual_winning_symbols():
    def obs(t, actual, y):
        return {"seen": t, "actual": actual, "raw": y, "calibrated": y}

    rows = [obs(START, 0.1, 0.09), obs(START, 0.02, 0.01), obs(START + 300_000, -0.02, 0.01)]
    result = audit.grouped(rows, START)
    assert result["best_block_start"] == START
    assert result["better_than_flat"] == result["worse_than_flat"] == 1
    assert result["mae_ex_best_against_flat_bp"] == {"flat": 200, "raw": 300, "calibrated": 300}
