"""Exercise the forward recorder with a synthetic clock and temporary evidence."""
import json
import os
from datetime import UTC, date, datetime, timedelta
from zipfile import ZipFile

import pytest

from scripts import observe_weekly_spot as observer
from scripts import research_weekly_spot as research


DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
FIRST = date(2024, 1, 1)
END = FIRST + 42 * DAY
SYMBOLS = ("BTCUSDT", "ETHUSDT")
DECISIONS = [FIRST + offset * DAY for offset in range(0, 42, 7)]


def test_failed_evidence_publish_is_retryable_and_cannot_replace_existing(tmp_path, monkeypatch):
    target = tmp_path / "decision-2024-01-01.json"

    def fail_flush(fd):
        raise OSError("simulated write failure")

    with monkeypatch.context() as failure:
        failure.setattr(observer.os, "fsync", fail_flush)
        with pytest.raises(OSError, match="simulated write failure"):
            observer.write_once(target, {"value": "failed"})
    assert list(tmp_path.iterdir()) == []
    observer.write_once(target, {"value": "preserve"})
    with pytest.raises(FileExistsError):
        observer.write_once(target, {"value": "not allowed"})
    assert json.loads(target.read_bytes()) == {"value": "preserve"}
    assert list(tmp_path.iterdir()) == [target]


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    plan = {
        "assets": list(SYMBOLS),
        "initial_usdt": 10_000,
        "target_pct_per_asset": 4,
        "lookback_days": [28, 84],
        "lag_days": 2,
        "rebalance_band_pct": 1,
        "decision_spacing_days": 7,
        "fee_bps": 10,
        "slip_bps": {"base": 5, "stress": 15},
        "min_daily_quote_usdt": 1_000_000,
        "max_participation_pct": 0.1,
        "max_drawdown_pct": 8,
        "forward": {"start": str(FIRST), "end": str(END), "days": 42, "min_round_trips": 2},
    }
    model = {"weights": [1, 0, 0, 0, 0, 0], "mean": [0] * 5, "scale": [1] * 5}
    summary = {
        arm: {
            scenario: {"passed": True, "net_usdt": 100, "chained_dd_pct": 1}
            for scenario in research.COSTS
        }
        for arm in research.ARMS
    }
    clock = [observer.bound(FIRST - DAY) + HOUR]
    tape = {
        symbol: {
            FIRST + i * DAY: research.Bar(401 + i, 399 + i, 400 + i, 10_000_000, 1_000)
            for i in range(-86, 43)
        }
        for symbol in SYMBOLS
    }
    receipts = {}
    for symbol, bars in tape.items():
        for ended in bars:
            name = f"{symbol}-1d-{ended - DAY}.zip"
            receipts[name] = (ended, observer.bound(ended) + HOUR, research.fingerprint(name))

    def closed_only(market, request_plan, cutoff):
        assert market == tmp_path / "forward" / "market"
        assert request_plan is plan
        return (
            {s: {d: bar for d, bar in bars.items() if d <= cutoff} for s, bars in tape.items()},
            {name: row for name, row in receipts.items() if row[0] <= cutoff},
        )

    persist = observer.write_once

    def write_at_clock(path, payload):
        persist(path, payload)
        timestamp = clock[0].timestamp()
        os.utime(path, (timestamp, timestamp))

    (tmp_path / "forward").mkdir()
    monkeypatch.setattr(observer, "approved", lambda root: (plan, {"model": model, "summary": summary}))
    monkeypatch.setattr(observer, "now", lambda: clock[0])
    monkeypatch.setattr(observer, "read_daily", closed_only)
    monkeypatch.setattr(observer, "write_once", write_at_clock)
    return tmp_path, plan, model, clock, tape, receipts


def _observe_all(root, clock):
    for i, decision in enumerate(DECISIONS, start=1):
        clock[0] = observer.bound(decision) + HOUR
        progress = observer.run(root)
        assert progress["status"] == "OBSERVING"
        assert progress["recorded"] == i
        assert progress["required"] == 6
        assert progress["next_utc"] == str(DECISIONS[i] if i < 6 else END)
        assert progress["closed_through"] == str(decision - 2 * DAY)
        path = root / "forward" / f"decision-{decision}.json"
        payload = path.read_bytes()
        stamp = path.stat().st_mtime_ns
        packet = json.loads(payload)
        assert packet["recorded_utc"] == clock[0].isoformat()
        assert packet["as_of"] == str(decision - 2 * DAY)
        assert packet["orders"]["rules"]["base"]["fill"] == str(decision + DAY)
        clock[0] += HOUR
        assert observer.run(root) == progress
        assert path.read_bytes() == payload
        assert path.stat().st_mtime_ns == stamp
        assert not (root / "forward" / "final.json").exists()


def test_six_pre_fill_records_are_idempotent_and_final_ledger_matches_direct_replay(pilot):
    root, plan, model, clock, tape, _ = pilot
    progress = observer.run(root)
    assert progress["status"] == "WAITING"
    assert progress["recorded"] == 0
    assert list((root / "forward").iterdir()) == []

    _observe_all(root, clock)
    clock[0] = observer.bound(END) + 2 * HOUR
    result = observer.run(root)
    assert result["status"] == "SCORED"
    assert result["primary_passed"]
    assert not result["model_increment"]
    final = root / "forward" / "final.json"
    report = json.loads(final.read_bytes())
    assert len(list((root / "forward").glob("decision-*.json"))) == 6
    assert report["feed"]["archives"] == 2 * (86 + 1 + 42)
    for arm in research.ARMS:
        for cost in research.COSTS:
            expected = research.simulate(tape, plan, model, FIRST, END, arm, cost)
            assert report["cases"][arm][cost] == expected
    raw = final.read_bytes()
    assert observer.run(root) == result
    assert final.read_bytes() == raw


def test_flat_prices_cannot_pass_even_with_complete_records(pilot):
    root, _, _, clock, tape, _ = pilot
    for bars in tape.values():
        bars.update({day: research.Bar(101, 99, 100, 10_000_000, 1_000) for day in bars})
    _observe_all(root, clock)
    clock[0] = observer.bound(END) + 2 * HOUR
    assert observer.run(root)["primary_passed"] is False
    report = json.loads((root / "forward" / "final.json").read_bytes())
    assert report["passed"] == {"local_ml": False, "rules": False}
    assert report["cases"]["rules"]["stress"]["net_usdt"] == 0
    assert report["cases"]["rules"]["stress"]["round_trips"] == 0
    assert report["cases"]["buy_hold"]["stress"]["net_usdt"] < 0


def test_missing_decision_cannot_be_backfilled(pilot):
    root, _, _, clock, _, _ = pilot
    clock[0] = observer.bound(FIRST + DAY)
    with pytest.raises(ValueError, match="Missed a required decision"):
        observer.run(root)
    assert list((root / "forward").iterdir()) == []


@pytest.mark.parametrize(
    ("alteration", "expected"),
    [
        ("receipt", "Input, model, decision or chain mismatch"),
        ("late_receipt", "Archive arrived after the recorded decision"),
        ("order", "Input, model, decision or chain mismatch"),
        ("late_mtime", "Recorded decision cannot be verified before fill"),
    ],
)
def test_recorded_evidence_rejects_tampering_and_late_receipts(pilot, alteration, expected):
    root, _, _, clock, _, receipts = pilot
    clock[0] = observer.bound(FIRST) + HOUR
    observer.run(root)
    clock[0] += 2 * HOUR
    path = root / "forward" / f"decision-{FIRST}.json"
    if alteration in ("receipt", "late_receipt"):
        name = f"BTCUSDT-1d-{FIRST - 3 * DAY}.zip"
        day, received, digest = receipts[name]
        if alteration == "receipt":
            digest = "e" * 64
        else:
            received = clock[0]
        receipts[name] = (day, received, digest)
    elif alteration == "order":
        payload = json.loads(path.read_bytes())
        payload["orders"]["rules"]["base"]["signals"]["BTCUSDT"]["quantity"] += 0.1
        stamp = path.stat().st_mtime_ns
        path.write_text(json.dumps(payload), encoding="utf-8")
        os.utime(path, ns=(stamp, stamp))
    else:
        stamp = observer.bound(FIRST + DAY).timestamp()
        os.utime(path, (stamp, stamp))
    with pytest.raises(ValueError, match=expected):
        observer.run(root)


def _write_day(market, symbol, opened, received):
    name = f"{symbol}-1d-{opened}"
    path = market / f"{name}.zip"
    start = (opened - date(1970, 1, 1)).days * 86_400_000
    row = f"{start},100,102,98,101,10000,{start + 86_400_000 - 1},1000000,5,0,0,0"
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{name}.csv", row)
    digest = research.sha(path.read_bytes())
    path.with_suffix(".zip.CHECKSUM").write_text(f"{digest} *{path.name}\n", encoding="ascii")
    receipt = path.with_suffix(".zip.receipt.json")
    receipt.write_text(json.dumps({
        "received_utc": received.isoformat(),
        "sha256": digest,
        "url": f"{research.DATA}/daily/klines/{symbol}/1d/{path.name}",
    }), encoding="utf-8")


@pytest.mark.parametrize("condition", ["missing", "preclose_receipt", "future_receipt", "valid"])
def test_read_daily_checks_archive_presence_and_receipt_time(tmp_path, monkeypatch, condition):
    plan = {
        "assets": [SYMBOLS[0]],
        "lookback_days": [0],
        "lag_days": 0,
        "forward": {"start": str(FIRST), "end": str(END), "days": 42},
    }
    cutoff = FIRST + DAY
    now = observer.bound(cutoff) + 2 * HOUR
    monkeypatch.setattr(observer, "now", lambda: now)
    opening = FIRST - DAY
    _write_day(tmp_path, SYMBOLS[0], opening, observer.bound(opening + DAY) + HOUR)
    if condition == "missing":
        with pytest.raises(FileNotFoundError, match=f"{FIRST}.zip.receipt.json"):
            observer.read_daily(tmp_path, plan, cutoff)
        return
    if condition == "preclose_receipt":
        received = observer.bound(cutoff) - HOUR
    elif condition == "future_receipt":
        received = now + HOUR
    else:
        received = now - HOUR
    _write_day(tmp_path, SYMBOLS[0], FIRST, received)
    if condition != "valid":
        with pytest.raises(ValueError, match="Unverifiable daily source/time"):
            observer.read_daily(tmp_path, plan, cutoff)
        return
    tape, receipts = observer.read_daily(tmp_path, plan, cutoff)
    assert list(tape[SYMBOLS[0]]) == [FIRST, cutoff]
    assert receipts[f"{SYMBOLS[0]}-1d-{FIRST}.zip"][:2] == (cutoff, received)
