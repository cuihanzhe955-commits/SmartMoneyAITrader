"""Isolated clock/SQLite rehearsal; no production database or market session."""

from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import spot_shadow_data as ds
from scripts import spot_shadow_watch as watch
from scripts import spot_shadow_score as audit

S = "BTCUSDT"
START = 32000000 * ds.MINUTE


def make_data(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("""CREATE TABLE obs (sym,slot,time,event,bid,ask,mid,x,trained,predicted,src,
                        status,at,future_event,actual,future_bid,future_ask)""")
        for offset in range(-18, 8):
            t = START + offset * ds.MINUTE + 300
            row = (
                S,
                t // ds.MINUTE,
                t,
                t - 100,
                99.9,
                100.1,
                100.0,
                json.dumps([1, 0.1, 0.8, 0, 0]),
                10,
                0.001,
                "REST",
                "scored",
                t + 301000,
                t + 300100,
                0.002,
                100.1,
                100.3,
            )
            db.execute("INSERT INTO obs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
        db.commit()


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    p = dict(future_from=START, future_before=START + 7 * 60000, assets=[S], desk=7)
    cfg = dict(
        block_minutes=6,
        finalize_ms=340000,
        loss_bp=25.0,
        temperature=2.0,
        min_group=1,
        shocks=dict(
            jump_bp=35.0,
            mad_multiple=5.0,
            spread_bp=10.0,
            spread_multiple=3.0,
            breadth_fraction=0.7,
            breadth_bp=12.0,
            min_peers=8,
        ),
    )
    stub = dict(sealed=START - 50000, model="fixture")
    net = {
        "input_layer.weight": np.zeros((1, 8)),
        "input_layer.bias": np.zeros(1),
        "head.weight": np.zeros((4, 1)),
        "head.bias": np.asarray([0.6, 0.0, 0.2, 0.0]),
    }
    for i in range(4):
        net[f"blocks.{i}.weight"] = np.zeros((1, 2))
        net[f"blocks.{i}.bias"] = np.zeros(1)
    db = tmp_path / "fixture.sqlite3"
    make_data(db)
    prior = ds.digest(db)
    for mod in (ds, watch, audit):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(ds, "TAPE", db)
    real = ds.observations
    monkeypatch.setattr(
        ds, "observations", lambda a, b, training=False: real(a, b, training=training, path=db)
    )
    ds.save(tmp_path / "plan.json", p)
    ds.save(tmp_path / "secondary.json", cfg)
    monkeypatch.setattr(ds, "plan", lambda: p)
    monkeypatch.setattr(watch, "secondary", lambda _: cfg)
    monkeypatch.setattr(watch, "load_model", lambda *_: ([net], 0.5, stub))
    fake = SimpleNamespace(value=START - 100, desk=7)

    def tick(delta):
        fake.value += round(delta * 1000)
        status = dict(
            running=True,
            pid=fake.desk,
            ts=fake.value,
            demo_service=dict(phase="running", last_step=fake.value, last_check=fake.value),
        )
        (tmp_path / "status.json").write_bytes(ds.encode(status))

    monkeypatch.setattr(watch, "time", SimpleNamespace(monotonic=lambda: fake.value / 1000, sleep=tick))
    monkeypatch.setattr(ds, "ms", lambda: fake.value)
    return p, db, prior, fake


def test_forward_lab_never_writes_source_and_reconstructs_all_decisions(rehearsal, tmp_path):
    p, db, prior, _ = rehearsal
    assert watch.run("reviewed") == 0
    found, proof = audit.replay(p)
    assert proof["complete"] and len(found) == 7
    assert len(proof["updates"]) == 1 and proof["updates"][0]["n"] == 1
    assert proof["updates"][0]["used"]
    # 20 bp actual vs 1.5 bp TCN, 10 bp incumbent and zero. Favor the incumbent here.
    assert proof["end_weights"] == pytest.approx(watch.mix([1.48, 0.8, 1.6]))
    assert proof["end_weights"][1] > proof["end_weights"][0] > proof["end_weights"][2]
    assert proof["missing_context"] == proof["unobserved"] == 0
    assert ds.digest(db) == prior
    key = ds.digest(tmp_path / "predictions.jsonl")
    with pytest.raises(ValueError, match="no restart"):
        watch.run("reviewed")
    assert ds.digest(tmp_path / "predictions.jsonl") == key


def test_source_change_breaks_reproduction(rehearsal):
    p, db, _, _ = rehearsal
    watch.run("reviewed")
    with closing(sqlite3.connect(db)) as c:
        c.execute("UPDATE obs SET predicted=0.0019 WHERE slot=?", (START // ds.MINUTE,))
        c.commit()
    with pytest.raises(ValueError, match="not reproducible"):
        audit.replay(p)


def test_observer_stops_if_desk_identity_changes_and_cannot_arm(rehearsal):
    p, db, prior, clk = rehearsal
    clk.desk = 99
    assert watch.run("reviewed") == 1
    found, proof = audit.replay(p)
    assert not found and not proof["complete"] and proof["end"]["reason"] == "desk_unconfirmed"
    assert ds.digest(db) == prior


def test_future_slot_cannot_be_backfilled(rehearsal, tmp_path):
    _, db, prior, clk = rehearsal
    clk.value = START + 1
    with pytest.raises(ValueError, match="no restart"):
        watch.run("reviewed")
    assert not (tmp_path / "predictions.jsonl").exists()
    assert ds.digest(db) == prior
