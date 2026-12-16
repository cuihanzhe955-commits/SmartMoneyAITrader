"""An isolated feed can learn from quotes, never from a synthetic wallet reset."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from scripts import spot_demo_feedback_capture as capture
from scripts import spot_demo_feedback_panel as panel
from scripts.spot_demo_feedback import Study

NOW = 1797171999000
SYM = "BTCUSDT"


def status(root, phase="running", age=0, pid=5):
    obj = {
        "pid": pid,
        "ts": NOW - age,
        "running": True,
        "demo_service": {"phase": phase, "last_step": NOW, "last_check": NOW},
    }
    (root / "status.json").write_text(json.dumps(obj), "utf8")


def raw(s=SYM, ts=NOW):
    return {
        "symbol": s,
        "closeTime": ts,
        "bidPrice": "99.99",
        "askPrice": "100",
        "bidQty": "2",
        "askQty": "2",
        "lastPrice": "99.99",
        "quoteVolume": "9000000",
    }


@pytest.fixture()
def root(tmp_path):
    folder = tmp_path / "spot-demo-v1"
    folder.mkdir()
    status(folder)
    with closing(sqlite3.connect(folder / "simulated.sqlite3")) as c, c:
        c.executescript("""
            CREATE TABLE cycles(owner TEXT, started INTEGER, deadline INTEGER, details TEXT);
            CREATE TABLE intents(owner TEXT,evidence TEXT);
        """)
        c.executemany(
            "INSERT INTO cycles VALUES(?,?,?,?)",
            [
                (who, NOW - 50000, NOW + 100000, json.dumps({"fee": fee, "metadata": "private"}))
                for who, fee in [("demo.hidden", ".0011"), ("paper.half", ".003")]
            ],
        )
    with closing(sqlite3.connect(folder / "public-5m.sqlite3")) as c, c:
        c.executescript("""
          CREATE TABLE obs(sym,slot,time,event,trained,predicted,src,status,at,future_event);
        """)
        for sym, ts, state, future in [
            (SYM, NOW, "pending", None),
            ("ETHUSDT", NOW, "scored", NOW),
            ("XLMUSDT", NOW, "pending", NOW + 1),
            ("AAVEUSDT", NOW + 1, "pending", None),
            ("DOTUSDT", NOW - 15001, "pending", None),
            ("UNLISTED", NOW, "pending", None),
        ]:
            c.execute(
                "INSERT INTO obs VALUES (?,?,?,?,?,?,?,?,?,?)",
                (sym, ts // 60000, ts, ts, 10, 0.001, "REST", state, None, future),
            )
    return folder


def clock():
    return SimpleNamespace(now=lambda: NOW, ready=lambda: True)


def test_preflight_never_reads_results_or_writes_inputs(root):
    before = {p: p.read_bytes() for p in root.iterdir()}
    item = capture.frame(clock(), root, 5, NOW + 1, lambda: [raw()])
    assert set(item["forecasts"]) == {SYM}
    assert item["fee"] == 0.0011
    assert "private" not in json.dumps(item) and "hidden" not in json.dumps(item)
    assert capture.frame(clock(), root, 5, NOW, lambda: [raw()])["forecasts"] == {}
    with closing(capture.readonly(root / "simulated.sqlite3")) as c:
        assert c.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            c.execute("DELETE FROM intents")
    assert {p: p.read_bytes() for p in root.iterdir()} == before


@pytest.mark.parametrize(
    "phase,age,pid,exc",
    [
        ("idle", 0, 5, capture.StopCapture),
        ("paused", 0, 5, capture.StopCapture),
        ("unconfirmed", 0, 5, capture.Inactive),
        ("running", 20001, 5, capture.Inactive),
        ("running", 0, 6, capture.StopCapture),
    ],
)
def test_invalid_health_does_not_even_fetch(root, phase, age, pid, exc):
    status(root, phase, age, pid)
    with pytest.raises(exc):
        capture.frame(clock(), root, 5, NOW + 1, lambda: pytest.fail("unexpected read"))


def test_disarm_during_fetch_drops_frame(root):
    def interrupted():
        status(root, "paused")
        return [raw()]

    with pytest.raises(capture.StopCapture):
        capture.frame(clock(), root, 5, NOW + 1, interrupted)


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO intents VALUES ('demo.hidden',NULL)",
        "UPDATE cycles SET deadline=0",
        "INSERT INTO cycles SELECT * FROM cycles WHERE owner GLOB 'demo.*'",
        "UPDATE cycles SET details='{\"fee\":0.0001}'",
    ],
)
def test_ambiguous_or_uncertain_receipts_block_input(root, sql):
    with closing(sqlite3.connect(root / "simulated.sqlite3")) as db, db:
        db.execute(sql)
    with pytest.raises(capture.Inactive):
        capture.account_fee(root, NOW)


def test_per_symbol_filter_and_identity_guards():
    assert set(capture.books([raw(), raw("ETHUSDT", NOW - 6001), raw("FILUSDT", NOW + 1)], NOW)) == {SYM}
    for group in ([raw(), raw()], [raw("OTHERUSDT")], [None], {}):
        with pytest.raises(ValueError):
            capture.books(group, NOW)


@pytest.mark.parametrize("code", [301, 403, 418, 429, 451])
def test_restricted_endpoint_is_terminal_and_no_redirect(code, monkeypatch):
    calls = []

    class Response:
        status = code

    class Client:
        def __init__(self, host, timeout):
            assert host == "demo-api.binance.com"

        def request(self, method, path):
            calls.append((method, path))

        def getresponse(self):
            return Response()

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(capture.http.client, "HTTPSConnection", Client)
    with pytest.raises(capture.StopCapture):
        capture.public_books()
    assert calls == [("GET", capture.PATH), "closed"]
    assert capture.PATH.startswith("/api/v3/ticker/24hr?symbols=")


def test_summary_hides_untrusted_fields_and_suppresses_stale_status(root):
    directory = root.parent / "spot-demo-feedback-v1"
    directory.mkdir()
    study = Study()
    issued = study.step(capture.frame(clock(), root, 5, NOW + 1, lambda: [raw()]))
    assert len(issued) == 1
    issued[0]["quote"]["ask"] = 1
    issued[0]["gain"] = 100
    assert next(iter(study.pending.values()))["quote"]["ask"] == 100
    assert next(iter(study.pending.values()))["gain"] == 0
    values = panel.summarize(study, NOW, NOW, "collecting")
    panel.publish(directory, dict(values, extra="private"))
    assert panel.load_panel(root, NOW) == values
    assert panel.load_panel(root, NOW + 30001)["phase"] == "stale"
    assert panel.load_panel(root, NOW - 1) is None
    for change in (
        {"phase": "complete"},
        {"start": "private"},
        {"pending": False},
        {"flat": 22},
        {"signals": 2},
        {"trained": 2},
        {"ts": NOW + 1},
        {"profitable": 1},
    ):
        panel.publish(directory, dict(values, **change))
        assert panel.load_panel(root, NOW) is None
    (directory / panel.NAME).write_text("{" * 5000, "utf8")
    assert panel.load_panel(root, NOW) is None
