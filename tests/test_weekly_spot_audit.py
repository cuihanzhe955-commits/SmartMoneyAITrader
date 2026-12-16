"""Independent forward audit over local ZIPs and producer records."""
import json
import os
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import audit_weekly_forward as auditor
from scripts import observe_weekly_spot as observer
from scripts import research_weekly_spot as research


DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
FIRST = date(2024, 1, 1)
END = FIRST + 42 * DAY
SYMBOLS = ("BTCUSDT", "ETHUSDT")
DUE = [FIRST + i * DAY for i in range(0, 42, 7)]


def _json_at(path, payload, timestamp):
    path.write_text(json.dumps(payload), encoding="utf-8")
    stamp = timestamp.timestamp()
    os.utime(path, (stamp, stamp))


def _write_day(pilot, symbol, ended, value):
    opened = ended - DAY
    archive_path = pilot.folder / "market" / f"{symbol}-1d-{opened}.zip"
    start = (opened - date(1970, 1, 1)).days * 86_400_000
    quote, trades = 10_000_000, 1_000
    row = f"{start},{value},{value+1},{value-1},{value},100,{start+86_400_000-1},{quote},{trades},0,0,0"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{archive_path.stem}.csv", row)
    checksum = research.sha(archive_path.read_bytes())
    archive_path.with_suffix(".zip.CHECKSUM").write_text(
        f"{checksum}  {archive_path.name}\n", encoding="ascii",
    )
    received = observer.bound(ended) + HOUR
    receipt = {
        "sha256": checksum,
        "received_utc": received.isoformat(),
        "url": f"{research.DATA}/daily/klines/{symbol}/1d/{archive_path.name}",
    }
    receipt_path = archive_path.with_suffix(".zip.receipt.json")
    _json_at(receipt_path, receipt, received)
    pilot.receipts[archive_path.name] = (ended, received, research.fingerprint(receipt))
    pilot.tape[symbol][ended] = research.Bar(value + 1, value - 1, value, quote, trades)


def _through(pilot, cutoff):
    while pilot.next_close <= cutoff:
        ended = pilot.next_close
        gain = 0 if pilot.flat else (ended - FIRST).days
        for index, symbol in enumerate(SYMBOLS):
            _write_day(pilot, symbol, ended, 400 + 100 * index + gain)
        pilot.next_close += DAY


def _record(pilot, decision):
    stamp = observer.bound(decision) + 2 * HOUR
    _through(pilot, decision - 2 * DAY)
    parent = research.fingerprint(pilot.records[-1]) if pilot.records else observer.SCORE_HASH
    record = observer.packet(pilot.tape, pilot.receipts, pilot.plan, pilot.model, decision, stamp, parent)
    _json_at(pilot.folder / f"decision-{decision}.json", record, stamp)
    pilot.records.append(record)


def _complete(pilot):
    for decision in DUE:
        _record(pilot, decision)
    _through(pilot, END)
    stamp = observer.bound(END) + 2 * HOUR
    score = observer.final_score(pilot.tape, pilot.plan, pilot.model, pilot.records, pilot.historical)
    score["feed"] = observer.source_proof(pilot.receipts, END, stamp)
    _json_at(pilot.folder / "final.json", score, stamp)
    return score, stamp


def _audit(pilot, clock, known_receipts=None):
    return auditor.audit_state(
        pilot.folder, pilot.plan, pilot.model, pilot.historical, observer.SCORE_HASH,
        pilot.observer_hash, known_receipts or {}, clock,
    )


@pytest.fixture
def pilot(tmp_path):
    folder = tmp_path / "forward"
    (folder / "market").mkdir(parents=True)
    plan = {
        "assets": list(SYMBOLS),
        "comparators": list(research.ARMS),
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
        "primary": "rules",
        "forward": {"start": str(FIRST), "end": str(END), "days": 42, "min_round_trips": 2},
    }
    historical = {
        arm: {cost: {"passed": True, "net_usdt": 100, "chained_dd_pct": 1} for cost in research.COSTS}
        for arm in research.ARMS
    }
    return SimpleNamespace(
        folder=folder,
        plan=plan,
        model={"weights": [1, 0, 0, 0, 0, 0], "mean": [0] * 5, "scale": [1] * 5},
        historical=historical,
        records=[],
        tape={s: {} for s in SYMBOLS},
        receipts={},
        flat=False,
        next_close=FIRST - 86 * DAY,
        observer_hash=research.sha(Path(observer.__file__).read_bytes()),
    )


def test_gate_requires_mature_independently_verified_paper_result(pilot):
    _through(pilot, FIRST - 2 * DAY)
    waiting = _audit(pilot, observer.bound(FIRST - DAY) + 2 * HOUR)
    assert waiting["status"] == "WAITING"
    assert waiting.get("primary_passed") is not True

    due = _audit(pilot, observer.bound(FIRST) + HOUR)
    assert due["status"] == "DUE"
    assert due["primary_passed"] is None

    _record(pilot, FIRST)
    observation = _audit(pilot, observer.bound(FIRST) + 3 * HOUR)
    assert observation["status"] == "OBSERVING"
    assert observation.get("primary_passed") is not True

    for decision in DUE[1:]:
        _record(pilot, decision)
    _through(pilot, END - DAY)
    pending = _audit(pilot, observer.bound(END - DAY) + 2 * HOUR)
    assert pending["status"] == "OBSERVING"
    assert pending.get("primary_passed") is not True

    _through(pilot, END)
    stamp = observer.bound(END) + 2 * HOUR
    awaiting = _audit(pilot, stamp)
    assert awaiting["status"] == "AWAITING_FINAL"
    assert awaiting["primary_passed"] is None

    score = observer.final_score(pilot.tape, pilot.plan, pilot.model, pilot.records, pilot.historical)
    score["feed"] = observer.source_proof(pilot.receipts, END, stamp)
    _json_at(pilot.folder / "final.json", score, stamp)
    complete = _audit(pilot, stamp)
    assert complete["status"] == "VERIFIED"
    assert complete["primary_passed"] is True


def test_verified_flat_tape_cannot_pass_profit_gate(pilot):
    pilot.flat = True
    score, stamp = _complete(pilot)
    assert score["cases"]["rules"]["base"]["net_usdt"] == 0
    report = _audit(pilot, stamp)
    assert report["status"] == "VERIFIED"
    assert report["primary_passed"] is False


def test_required_decision_missing_after_fill_deadline(pilot):
    _through(pilot, FIRST - 2 * DAY)
    with pytest.raises(ValueError):
        _audit(pilot, observer.bound(FIRST + DAY))


def test_required_archive_missing_during_observation(pilot):
    _record(pilot, FIRST)
    archive = pilot.folder / "market" / f"{SYMBOLS[0]}-1d-{FIRST - 3 * DAY}.zip"
    archive.unlink()
    with pytest.raises(ValueError):
        _audit(pilot, observer.bound(FIRST) + 3 * HOUR)


def test_no_decision_can_survive_a_changed_zip(pilot):
    _record(pilot, FIRST)
    archive = pilot.folder / "market" / f"{SYMBOLS[1]}-1d-{FIRST - 3 * DAY}.zip"
    with archive.open("ab") as out:
        out.write(b"tampering")
    with pytest.raises(ValueError, match="checksum"):
        _audit(pilot, observer.bound(FIRST) + 3 * HOUR)


def test_forged_profit_on_zero_net_and_early_inventory_release_fail(pilot):
    pilot.flat = True
    score, stamp = _complete(pilot)
    score["primary_passed"] = True
    score["passed"]["rules"] = True
    _json_at(pilot.folder / "final.json", score, stamp)
    with pytest.raises(ValueError, match="unsubstantiated"):
        _audit(pilot, stamp)
    score["primary_passed"] = score["passed"]["rules"] = False
    score["cases"]["buy_hold"]["stress"]["ledger"][-1]["day"] = str(END - DAY)
    _json_at(pilot.folder / "final.json", score, stamp)
    with pytest.raises(ValueError, match="fill order"):
        _audit(pilot, stamp)


def test_final_model_increment_must_have_independent_support(pilot):
    score, stamp = _complete(pilot)
    score["model_increment"] = not score["model_increment"]
    _json_at(pilot.folder / "final.json", score, stamp)
    with pytest.raises(ValueError, match="unsubstantiated"):
        _audit(pilot, stamp)


def test_duplicate_field_cannot_hide_flag():
    with pytest.raises(ValueError, match="duplicate JSON member"):
        auditor.strict_json(b'{"primary_passed":false,"primary_passed":true}')


def test_premature_final_claim_is_rejected(pilot):
    _record(pilot, FIRST)
    stamp = observer.bound(FIRST) + 3 * HOUR
    _json_at(pilot.folder / "final.json", {"primary_passed": True}, stamp)
    with pytest.raises(ValueError):
        _audit(pilot, stamp)


@pytest.mark.parametrize("change", ["wrong_parent", "different_quantity", "expired_mtime"])
def test_decision_integrity_is_independent_of_producer(pilot, change):
    _record(pilot, FIRST)
    path = pilot.folder / f"decision-{FIRST}.json"
    payload = json.loads(path.read_bytes())
    stamp = observer.bound(FIRST) + 2 * HOUR
    if change == "wrong_parent":
        payload["parent"] = "0" * 64
    elif change == "different_quantity":
        payload["orders"]["rules"]["stress"]["signals"][SYMBOLS[0]]["quantity"] += 1
    else:
        stamp = observer.bound(FIRST + DAY)
    _json_at(path, payload, stamp)
    with pytest.raises(ValueError):
        _audit(pilot, observer.bound(FIRST + DAY) + HOUR)


@pytest.mark.parametrize("change", ["late_archive", "changed_warmup_receipt"])
def test_archive_cutoff_and_frozen_receipt_are_enforced(pilot, change):
    _record(pilot, FIRST)
    name = f"{SYMBOLS[0]}-1d-{FIRST - 3 * DAY}.zip.receipt.json"
    path = pilot.folder / "market" / name
    known = {}
    receipt = json.loads(path.read_bytes())
    stamp = observer.bound(FIRST) + 3 * HOUR
    if change == "late_archive":
        received = observer.bound(FIRST) + 2 * HOUR + timedelta(minutes=10)
        receipt["received_utc"] = received.isoformat()
        _json_at(path, receipt, received)
    else:
        known[name] = research.sha(path.read_bytes())
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        _audit(pilot, stamp, known)


@pytest.mark.parametrize("change", ["fee", "profit_flag"])
def test_final_result_requires_reconciliation_and_correct_claim(pilot, change):
    score, stamp = _complete(pilot)
    assert score["primary_passed"] is True
    if change == "fee":
        score["cases"]["rules"]["base"]["ledger"][0]["fee"] += .01
    else:
        score["primary_passed"] = False
    _json_at(pilot.folder / "final.json", score, stamp)
    with pytest.raises(ValueError):
        _audit(pilot, stamp)
