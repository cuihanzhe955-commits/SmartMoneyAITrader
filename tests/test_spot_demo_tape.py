"""针对 5 分钟公开盘口观察学习器 Tape 的合成单元测试。"""

import sqlite3
import pytest

from scripts.spot_demo_ledger import DemoError, FEE, SLIP
from scripts.spot_demo_tape import GRACE, HORIZON, INTERVAL, Tape


def _q(sym, ts, bid="100.0", ask="100.2", last="100.1", bq="10", aq="10", qv="2000000"):
    return {
        "symbol": sym,
        "ts": ts,
        "bid": bid,
        "ask": ask,
        "last": last,
        "bid_qty": bq,
        "ask_qty": aq,
        "quote_volume": qv,
    }


def test_timing_duplicate_minute_future_and_lag(tmp_path):
    """验证未来时间戳拒收、同分钟去重、时间回退保护及本地/事件 300s 双重滞后门限。"""
    t0 = 600_000
    tape = Tape(tmp_path)
    try:
        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + 500)}, {"BTCUSDT": "REST"}, t0)
        assert tape.db.execute("SELECT count(*) FROM obs").fetchone()[0] == 0

        tape.update({"BTCUSDT": _q("BTCUSDT", t0)}, {"BTCUSDT": "REST"}, t0)
        with pytest.raises(DemoError):
            tape.update({"BTCUSDT": _q("BTCUSDT", t0 - 1)}, {"BTCUSDT": "REST"}, t0 - 1)
        with pytest.raises(DemoError):
            tape.update({}, {}, True)

        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + 30_000)}, {"BTCUSDT": "REST"}, t0 + 30_000)
        rows = tape.db.execute("SELECT * FROM obs WHERE sym='BTCUSDT'").fetchall()
        assert len(rows) == 1 and rows[0]["event"] == t0

        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + HORIZON - 1)}, {"BTCUSDT": "REST"}, t0 + HORIZON - 1)
        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + HORIZON - 1000)}, {"BTCUSDT": "REST"}, t0 + HORIZON)
        assert (
            tape.db.execute(
                "SELECT status FROM obs WHERE sym='BTCUSDT' AND slot=?", (t0 // INTERVAL,)
            ).fetchone()[0]
            == "pending"
        )
        assert tape.db.execute("SELECT count(*) FROM weights").fetchone()[0] == 0

        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + HORIZON)}, {"BTCUSDT": "WebSocket"}, t0 + HORIZON + 1000)
        assert (
            tape.db.execute(
                "SELECT status FROM obs WHERE sym='BTCUSDT' AND slot=?", (t0 // INTERVAL,)
            ).fetchone()[0]
            == "scored"
        )
        assert tape.db.execute("SELECT n FROM weights WHERE sym='BTCUSDT'").fetchone()[0] == 1
    finally:
        tape.close()


def test_delayed_forecast_scoring_and_restart_immutability(tmp_path):
    """验证基于真实事前预测的延迟评分、重启状态恢复及历史字段不可变性。"""
    t0 = 600_000
    t1 = t0 + HORIZON
    t2 = t1 + HORIZON
    tape = Tape(tmp_path)
    tape.update({"BTCUSDT": _q("BTCUSDT", t0, "100.0", "100.2", "100.1")}, {"BTCUSDT": "REST"}, t0)
    tape.update({"BTCUSDT": _q("BTCUSDT", t1, "101.0", "101.2", "101.1")}, {"BTCUSDT": "WebSocket"}, t1)
    p1 = tape.snapshot()["rows"]["BTCUSDT"]["predicted"]
    assert p1 is not None
    tape.close()

    tape = Tape(tmp_path)
    snap = tape.snapshot()
    assert snap["totals"] == {"scored": 1, "pending": 1}
    assert snap["evaluation"]["n"] == 0 and snap["evaluation"]["mae"] is None
    assert snap["rows"]["BTCUSDT"] == {"time": t1, "trained": 1, "predicted": p1}

    tape.update({"BTCUSDT": _q("BTCUSDT", t2, "102.0", "102.2", "102.1")}, {"BTCUSDT": "REST"}, t2)
    tape.update({"BTCUSDT": _q("BTCUSDT", t2, "105.0", "105.2", "105.1")}, {"BTCUSDT": "REST"}, t2)
    before = [
        dict(r) for r in tape.db.execute("SELECT * FROM obs WHERE sym='BTCUSDT' ORDER BY slot").fetchall()
    ]
    tape.close()

    tape = Tape(tmp_path)
    try:
        after = [
            dict(r)
            for r in tape.db.execute("SELECT * FROM obs WHERE sym='BTCUSDT' ORDER BY slot").fetchall()
        ]
        assert after[:2] == before[:2]
        r1 = after[1]
        expected_actual = (102.0 + 102.2) / (2 * 101.1) - 1
        expected_net = 102.0 / 101.2 * float((1 - SLIP) * (1 - FEE) / ((1 + SLIP) * (1 + FEE))) - 1
        assert r1["status"] == "scored" and r1["predicted"] == p1
        assert r1["actual"] == pytest.approx(expected_actual)
        assert r1["net"] == pytest.approx(expected_net)
        assert r1["error"] == pytest.approx(expected_actual - p1)
        ev = tape.snapshot()["evaluation"]
        assert ev["n"] == ev["nonzero"] == 1
        assert ev["mae"] == pytest.approx(abs(expected_actual - p1))
        assert ev["flat_mae"] == pytest.approx(abs(expected_actual))
        assert ev["hit"] == float(p1 * expected_actual > 0)
    finally:
        tape.close()


def test_missed_observation_never_imputed(tmp_path):
    """验证超过宽限期仍无有效未来报价时记为 missed，绝不插补结果或更新权重。"""
    t0 = 600_000
    late = t0 + HORIZON + GRACE + 1
    tape = Tape(tmp_path)
    try:
        tape.update({"BTCUSDT": _q("BTCUSDT", t0)}, {"BTCUSDT": "REST"}, t0)
        tape.update({"BTCUSDT": _q("BTCUSDT", late)}, {"BTCUSDT": "REST"}, late)
        row = tape.db.execute(
            "SELECT * FROM obs WHERE sym='BTCUSDT' AND slot=?", (t0 // INTERVAL,)
        ).fetchone()
        assert row["status"] == "missed"
        assert all(
            row[k] is None for k in ("future_event", "future_bid", "future_ask", "actual", "net", "error")
        )
        assert tape.db.execute("SELECT count(*) FROM weights WHERE sym='BTCUSDT'").fetchone()[0] == 0
    finally:
        tape.close()


def test_source_isolation_and_invalid_quotes_never_train(tmp_path):
    """验证来源白名单隔离及缺失/过期/异常报价均不入库也不触发训练。"""
    t0 = 600_000
    tape = Tape(tmp_path)
    try:
        quotes = {
            "BTCUSDT": _q("BTCUSDT", t0),
            "ETHUSDT": _q("ETHUSDT", t0),
            "LTCUSDT": _q("LTCUSDT", t0 - 6001),
            "XLMUSDT": _q("XLMUSDT", t0, bid="100.0", ask="101.0"),
            "BCHUSDT": _q("BCHUSDT", t0, qv="999999"),
        }
        sources = {
            "BTCUSDT": "REST",
            "ETHUSDT": "cache",
            "LTCUSDT": "REST",
            "XLMUSDT": "WebSocket",
            "BCHUSDT": "REST",
        }
        tape.update(quotes, sources, t0)
        assert [r[0] for r in tape.db.execute("SELECT sym FROM obs").fetchall()] == ["BTCUSDT"]

        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + HORIZON)}, {"BTCUSDT": "internal"}, t0 + HORIZON)
        assert tape.db.execute("SELECT count(*) FROM weights").fetchone()[0] == 0

        tape.update({"BTCUSDT": _q("BTCUSDT", t0 + HORIZON)}, {"BTCUSDT": "WebSocket"}, t0 + HORIZON + 1000)
        assert [r[0] for r in tape.db.execute("SELECT sym FROM weights").fetchall()] == ["BTCUSDT"]
        assert tape.db.execute("SELECT count(*) FROM obs WHERE sym!='BTCUSDT'").fetchone()[0] == 0
    finally:
        tape.close()


def test_restart_across_minute_edge_cannot_double_train_on_one_exchange_event(tmp_path):
    symbol = "BTCUSDT"
    first = 11 * INTERVAL - 900
    source = {symbol: "WebSocket"}
    tape = Tape(tmp_path)
    tape.update({symbol: _q(symbol, first)}, source, first)
    tape.close()
    tape = Tape(tmp_path)
    try:
        second = first + 1900
        tape.update({symbol: _q(symbol, second)}, source, second)
        due = second + HORIZON
        tape.update({symbol: _q(symbol, due)}, source, due)
        assert tape.db.execute("SELECT n FROM weights WHERE sym=?", (symbol,)).fetchone()[0] == 1
        assert tape.db.execute("SELECT count(*) FROM obs WHERE future_event=?", (due,)).fetchone()[0] == 1
        times = [row[0] for row in tape.db.execute("SELECT time FROM obs ORDER BY time")]
        assert all(r - l >= INTERVAL for l, r in zip(times, times[1:]))
    finally:
        tape.close()


def test_legacy_pending_pair_requires_two_distinct_outcomes_even_after_restart(tmp_path):
    sym, first = "BTCUSDT", 11 * INTERVAL - 800
    tape = Tape(tmp_path)
    tape.update({sym: _q(sym, first)}, {sym: "REST"}, first)
    second = first + 1300
    # Reproduce a pending pair left at a pre-fix minute boundary; do not patch the learner.
    with tape.db:
        tape.db.execute(
            """INSERT INTO obs (sym,slot,time,event,src,bid,ask,mid,x,trained,predicted,status)
            SELECT sym,slot+1,?,?,src,bid,ask,mid,x,trained,predicted,status FROM obs""",
            (second, second),
        )
    tape.close()
    now = second + HORIZON
    for n in range(2):
        tape = Tape(tmp_path)
        tape.update({sym: _q(sym, now)}, {sym: "REST"}, now + n)
        assert tape.db.execute("SELECT n FROM weights WHERE sym=?", (sym,)).fetchone()[0] == 1
        tape.close()
    tape = Tape(tmp_path)
    try:
        tape.update({sym: _q(sym, now + 2000)}, {sym: "WebSocket"}, now + 2000)
        assert tape.db.execute("SELECT n FROM weights WHERE sym=?", (sym,)).fetchone()[0] == 2
        assert tape.db.execute("SELECT count(distinct future_event) FROM obs").fetchone()[0] == 2
    finally:
        tape.close()


def test_transaction_rollback_and_integrity(tmp_path):
    """验证事务异常时原子回滚与数据库 WAL/损坏完整性校验。"""
    t0 = 600_000
    tape = Tape(tmp_path)
    assert tape.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert tape.db.execute("PRAGMA quick_check").fetchone()[0] == "ok"

    tape.update({"BTCUSDT": _q("BTCUSDT", t0)}, {"BTCUSDT": "REST"}, t0)
    before = tape.snapshot()
    assert before["totals"]["pending"] == 1
    with pytest.raises(DemoError):
        tape.update(
            {"BTCUSDT": _q("BTCUSDT", t0 + HORIZON), "ETHUSDT": _q("ETHUSDT", t0 + HORIZON, last="nan")},
            {"BTCUSDT": "REST", "ETHUSDT": "REST"},
            t0 + HORIZON,
        )
    assert tape.db.execute("SELECT status FROM obs WHERE sym='BTCUSDT'").fetchone()[0] == "pending"
    assert tape.db.execute("SELECT count(*) FROM obs").fetchone()[0] == 1
    assert tape.db.execute("SELECT count(*) FROM weights").fetchone()[0] == 0
    assert tape.stamp == t0 and tape.snapshot() == before
    tape.close()

    (tmp_path / "public-5m.sqlite3").write_bytes(b"corrupted-sqlite-header")
    with pytest.raises((DemoError, sqlite3.DatabaseError)):
        Tape(tmp_path)
