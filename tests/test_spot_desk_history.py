import os
import sqlite3
from pathlib import Path

import pytest

from scripts import spot_demo_market as market
from scripts.spot_demo_tape import HORIZON, INTERVAL, Tape
from scripts.spot_desk_history import History
from scripts.weekly_learning_store import encode

SYMBOL = "BTCUSDT"
DAY_MS = market.SPAN
NOW = market.midnight(market.ANCHOR + 35 * market.DAY)


def insert(
    db,
    time,
    *,
    symbol=SYMBOL,
    event=None,
    mid=100.0,
    state="pending",
    at=None,
    future=None,
    prediction=None,
    actual=None,
    error=None,
):
    db.execute(
        """
        INSERT INTO obs (sym,slot,time,event,src,bid,ask,mid,x,trained,predicted,status,
                         at,future_event,actual,error)
        VALUES (?,?,?,?,?,?,?,?,'[]',0,?,?,?,?,?,?)
    """,
        (
            symbol,
            time // INTERVAL,
            time,
            time if event is None else event,
            "REST",
            99,
            101,
            mid,
            prediction,
            state,
            at,
            future,
            actual,
            error,
        ),
    )


def score(db, time, prediction, actual, *, at=None, error=None):
    due = time + HORIZON
    insert(
        db,
        time,
        state="scored",
        at=due if at is None else at,
        future=due,
        prediction=prediction,
        actual=actual,
        error=error if error is not None or prediction is None else actual - prediction,
    )


def make_day(folder, day, previous, *, price=102, verified=None):
    start = market.midnight(day)
    price_text = str(price)
    row = [
        start,
        "100",
        "120",
        "90",
        price_text,
        "50",
        start + DAY_MS - 1,
        "5000",
        12,
        "10",
        "1000",
        "0",
    ]
    raw = encode(
        {
            "date": str(day),
            "previous": previous,
            "source": market.PUBLIC + "klines",
            "verified_ms": start + DAY_MS if verified is None else verified,
            "data": {s: row for s in market.SYMBOLS},
        }
    )
    digest = market.digest(raw)
    path = folder / f"{day}_{digest}.json"
    path.write_bytes(raw)
    return path, digest


def test_missing_empty_and_invalid_arguments(tmp_path):
    root = tmp_path / "missing"
    history = History(root)
    assert history.read(SYMBOL, NOW) == {
        "points": [],
        "daily": [],
        "candles": [],
        "evaluated": 0,
        "directions": 0,
        "mae": None,
        "base_mae": None,
        "hit": None,
        "missing": 0,
        "trained": 0,
        "last_event": None,
        "last_score": None,
        "breaks": 0,
    }
    assert not root.exists()
    root.mkdir()
    (root / "public-5m.sqlite3").touch()
    (root / "public" / "days").mkdir(parents=True)
    view = history.read(SYMBOL, NOW)
    assert view["points"] == []
    assert view["candles"] == []
    assert sorted(path.name for path in root.iterdir()) == ["public", "public-5m.sqlite3"]
    for symbol in ("btcUSDT", "../BTCUSDT", "XYZUSDT", None):
        with pytest.raises(ValueError, match="symbol"):
            history.read(symbol, NOW)
    with pytest.raises(ValueError, match="cutoff"):
        history.read(SYMBOL, True)


def test_window_scores_gaps_and_future_filtering(tmp_path):
    tape = Tape(tmp_path)
    with tape.db:
        db = tape.db
        score(db, NOW - DAY_MS - INTERVAL, 0.015, 0.03)
        score(db, NOW - DAY_MS, None, 0.08)
        score(db, NOW - 12 * INTERVAL, 0.01, 0.02)
        score(db, NOW - 11 * INTERVAL, -0.01, 0.02)
        score(db, NOW - 10 * INTERVAL, 0.0, -0.03)
        score(db, NOW - 9 * INTERVAL, 0.01, 0.02, error=float("inf"))
        # A zero actual return also leaves the direction denominator unchanged.
        insert(
            db, NOW - 14 * INTERVAL, symbol="ETHUSDT", state="scored", prediction=0.01,
            at=NOW - 14 * INTERVAL + HORIZON, future=NOW - 14 * INTERVAL + HORIZON,
            actual=0.0, error=-0.01,
        )
        insert(db, NOW - 8 * INTERVAL, state="missed")
        insert(db, NOW - 7 * INTERVAL, state="pending", prediction=1, actual=1, error=0)
        score(db, NOW - 6 * INTERVAL, 0.01, 0.02, at=NOW + 1)
        insert(db, NOW - 4 * INTERVAL, state="missed")
        insert(db, NOW - 3 * INTERVAL, event=NOW + 1)
        insert(db, NOW - 2 * INTERVAL, mid=float("inf"))
        insert(db, NOW - INTERVAL, event=NOW - INTERVAL - 3, mid=104)
        insert(db, NOW + INTERVAL)
        insert(db, NOW - INTERVAL, symbol="ETHUSDT", mid=900)
    try:
        history = History(tmp_path)
        view = history.read(SYMBOL, NOW)
        assert view["points"] == [
            [t, 104 if t == NOW - INTERVAL else 100]
            for t in (
                NOW - DAY_MS,
                *(NOW - n * INTERVAL for n in (12, 11, 10, 9, 8, 7, 6, 4, 1)),
            )
        ]
        assert view["evaluated"] == 3
        assert view["directions"] == 2
        assert view["candles"] == []
        assert view["mae"] == pytest.approx((0.01 + 0.03 + 0.03) / 3)
        assert view["base_mae"] == pytest.approx((0.02 + 0.02 + 0.03) / 3)
        assert view["hit"] == 0.5
        assert view["missing"] == 1
        assert view["breaks"] == 3
        assert view["trained"] == 6
        assert view["last_event"] == NOW - INTERVAL - 3
        assert view["last_score"] == NOW - 9 * INTERVAL + HORIZON
        eth = history.read("ETHUSDT", NOW)
        assert eth["points"] == [[NOW - 14 * INTERVAL, 100], [NOW - INTERVAL, 900]]
        assert eth["evaluated"] == 1
        assert eth["directions"] == 0
        assert eth["hit"] is None
    finally:
        tape.close()


def test_wal_visibility_and_closed_reader_leaves_no_companions(tmp_path):
    tape = Tape(tmp_path)
    db = tape.db
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    path = tmp_path / "public-5m.sqlite3"
    checkpointed = path.read_bytes()
    try:
        with db:
            insert(db, NOW - INTERVAL)
        assert path.read_bytes() == checkpointed
        assert History(tmp_path).read(SYMBOL, NOW)["points"] == [[NOW - INTERVAL, 100]]
        db.execute("BEGIN IMMEDIATE")
        insert(db, NOW)
        assert History(tmp_path).read(SYMBOL, NOW)["points"] == [[NOW - INTERVAL, 100]]
        db.rollback()
    finally:
        tape.close()
    check = path.read_bytes()
    assert History(tmp_path).read(SYMBOL, NOW)["points"] == [[NOW - INTERVAL, 100]]
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == check


def test_daily_candles_and_closes_share_limit_cutoff_and_cache_revalidation(tmp_path):
    days = tmp_path / "public" / "days"
    days.mkdir(parents=True)
    previous = "binance-spot-1d/v1"
    paths = []
    for offset in range(36):
        day = market.ANCHOR + offset * market.DAY
        path, previous = make_day(
            days, day, previous, price=100 + offset / 10, verified=NOW + 1 if offset == 34 else None
        )
        paths.append(path)
    history = History(tmp_path)
    view = history.read(SYMBOL, NOW)
    assert view["daily"] == [
        [market.midnight(market.ANCHOR) + (i + 1) * DAY_MS - 1, 100 + i / 10] for i in range(4, 34)
    ]
    assert view["candles"] == [
        [time, 100.0, 120.0, 90.0, close, 5000.0] for time, close in view["daily"]
    ]
    after_verification = history.read(SYMBOL, NOW + 1)
    assert after_verification["daily"][-1] == [NOW - 1, 103.4]
    assert after_verification["candles"][-1] == [NOW - 1, 100.0, 120.0, 90.0, 103.4, 5000.0]
    earlier = history.read(SYMBOL, NOW - 32 * DAY_MS)
    assert len(earlier["daily"]) == len(earlier["candles"]) == 3
    paths[1].write_bytes(paths[1].read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        history.read(SYMBOL, NOW)
    paths[1].unlink()
    with pytest.raises(ValueError, match="sequence"):
        history.read(SYMBOL, NOW)


def test_archive_rejects_wrong_chain_and_open_day(tmp_path):
    days = tmp_path / "public" / "days"
    days.mkdir(parents=True)
    path, _ = make_day(days, market.ANCHOR, "wrong")
    with pytest.raises(ValueError):
        History(tmp_path).read(SYMBOL, NOW)
    path.unlink()
    make_day(days, market.ANCHOR, "binance-spot-1d/v1", verified=market.midnight(market.ANCHOR))
    with pytest.raises(ValueError):
        History(tmp_path).read(SYMBOL, NOW)


def test_rejects_linked_sources(tmp_path):
    root = tmp_path / "real"
    root.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        from _winapi import CreateJunction

        CreateJunction(str(root), str(alias))
    with pytest.raises(ValueError, match="Unsafe public history path"):
        History(alias).read(SYMBOL, NOW)
    target = tmp_path / "foreign.sqlite3"
    target.touch()
    db = root / "public-5m.sqlite3"
    os.link(target, db)
    with pytest.raises(ValueError, match="Unsafe public history path"):
        History(root).read(SYMBOL, NOW)
    db.unlink()
    days = root / "public" / "days"
    days.mkdir(parents=True)
    actual, _ = make_day(tmp_path, market.ANCHOR, "binance-spot-1d/v1")
    os.link(actual, days / actual.name)
    with pytest.raises(ValueError, match="Unsafe public history path"):
        History(root).read(SYMBOL, NOW)


def test_corrupt_database_and_orphaned_wal_surface(tmp_path):
    path = tmp_path / "public-5m.sqlite3"
    path.write_bytes(b"malformed")
    with pytest.raises(sqlite3.DatabaseError):
        History(tmp_path).read(SYMBOL, NOW)
    path.unlink()
    Tape(tmp_path).close()
    wal = Path(str(path) + "-wal")
    wal.touch()
    with pytest.raises(sqlite3.OperationalError, match="companions"):
        History(tmp_path).read(SYMBOL, NOW)
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name, wal.name]
