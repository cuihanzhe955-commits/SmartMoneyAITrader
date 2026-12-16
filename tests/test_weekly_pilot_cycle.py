"""Exercise the cycle coordinator with a temporary forward directory."""
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from scripts import weekly_pilot_cycle as pilot


DAY = timedelta(days=1)
START = date(2026, 12, 14)
END = START + 42 * DAY
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
WARMUP = START - 87 * DAY


def state(status, *, next_day=START, observed=0, archives=170, passed=None, chain="prior"):
    return {
        "status": status,
        "next_utc": str(next_day) if next_day else None,
        "observed": observed,
        "archives": archives,
        "primary_passed": passed,
        "model_increment": False if passed is not None else None,
        "chain": chain,
    }


@pytest.fixture
def cycle(tmp_path, monkeypatch):
    forward = tmp_path / "forward"
    forward.mkdir()
    (forward / "market").mkdir()
    fixed_plan = {"assets": SYMBOLS, "lookback_days": [28, 84], "lag_days": 2}
    case = SimpleNamespace(
        root=tmp_path,
        forward=forward,
        events=[],
        current=state("DUE"),
        result=state("OBSERVING", next_day=START + 7 * DAY, observed=1, chain="new"),
        response={"status": "OBSERVING", "recorded": 1},
        day=START,
        plan=fixed_plan,
        archives=170,
    )

    def audit(root):
        assert root == case.root
        case.events.append(("audit", case.current["status"]))
        return case.current.copy()

    def approved(root):
        assert root == case.root
        return case.plan, {}

    def fetch(destination, assets, start, stop):
        case.events.append(("fetch", destination, assets, start, stop))

    def check_inputs(root, plan, cutoff):
        assert root == case.root and plan is case.plan
        case.events.append(("preflight", cutoff))
        return case.archives

    def write(root, *, download):
        assert root == case.root and download is False
        case.events.append(("publish",))
        case.current = case.result
        return case.response

    monkeypatch.setattr(pilot, "audit_now", audit)
    monkeypatch.setattr(pilot.observer, "approved", approved)
    monkeypatch.setattr(pilot.observer, "limits", lambda plan: (START, END))
    monkeypatch.setattr(pilot.observer, "now", lambda: datetime.combine(case.day, datetime.min.time(), UTC))
    monkeypatch.setattr(pilot.observer, "fetch", fetch)
    monkeypatch.setattr(pilot, "check_inputs", check_inputs)
    monkeypatch.setattr(pilot.observer, "run", write)
    return case


@pytest.mark.parametrize(
    "status,next_day",
    [("DUE", START), ("AWAITING_FINAL", END)],
)
def test_offline_due_status_does_not_fetch_or_write(cycle, status, next_day):
    cycle.current = state(status, next_day=next_day)
    assert pilot.cycle(cycle.root) == cycle.current
    assert cycle.events == [("audit", status)]
    assert {path.name for path in cycle.forward.iterdir()} == {"market"}


def test_early_enabled_cycle_only_verifies_warmup(cycle):
    cycle.day = START - DAY
    cycle.current = state("WAITING")
    assert pilot.cycle(cycle.root, observe=True) == cycle.current
    assert cycle.events == [("audit", "WAITING"), ("preflight", START - 2 * DAY)]
    assert {path.name for path in cycle.forward.iterdir()} == {"market"}


def test_due_cycle_verifies_before_publishing_and_repeat_is_read_only(cycle):
    stop = START - 3 * DAY
    assert pilot.cycle(cycle.root, observe=True) == cycle.result
    assert cycle.events == [
        ("audit", "DUE"),
        ("audit", "DUE"),
        ("fetch", cycle.forward / "market", SYMBOLS, WARMUP, stop),
        ("preflight", START - 2 * DAY),
        ("audit", "DUE"),
        ("publish",),
        ("audit", "OBSERVING"),
    ]
    cycle.events.clear()
    assert pilot.cycle(cycle.root, observe=True) == cycle.result
    assert cycle.events == [("audit", "OBSERVING")]


def test_lock_excludes_another_handle_and_is_released_after_error(tmp_path):
    class Interrupted(RuntimeError):
        pass

    with pytest.raises(Interrupted):
        with pilot.exclusive(tmp_path):
            with pytest.raises(OSError):
                with pilot.exclusive(tmp_path):
                    pytest.fail("acquired the same lock with an independent handle")
            raise Interrupted

    with pilot.exclusive(tmp_path):
        assert (tmp_path / ".cycle.lock").is_file()


@pytest.mark.parametrize("fail_step", ["fetch", "check_inputs"])
def test_acquisition_failures_cannot_publish(cycle, monkeypatch, fail_step):
    def failed(*args):
        raise OSError(f"interrupted {fail_step}")

    if fail_step == "fetch":
        monkeypatch.setattr(pilot.observer, "fetch", failed)
    else:
        monkeypatch.setattr(pilot, "check_inputs", failed)
    with pytest.raises(OSError, match=fail_step):
        pilot.cycle(cycle.root, observe=True)
    assert ("publish",) not in cycle.events
    assert not list(cycle.forward.glob("decision-*.json"))
    with pilot.exclusive(cycle.forward):
        assert (cycle.forward / ".cycle.lock").is_file()


def test_evidence_change_during_fetch_inhibits_publication(cycle, monkeypatch):
    def changed(*args):
        cycle.current["chain"] = "changed"

    monkeypatch.setattr(pilot.observer, "fetch", changed)
    with pytest.raises(ValueError, match="changed evidence"):
        pilot.cycle(cycle.root, observe=True)
    assert ("publish",) not in cycle.events


@pytest.mark.parametrize("change", ["candle", "receipt"])
def test_preflight_rejects_source_disagreement(tmp_path, monkeypatch, change):
    plan = {"assets": ["BTCUSDT"], "lookback_days": [1], "lag_days": 1}
    opening = START - 3 * DAY
    cutoff = opening + DAY
    name = f"BTCUSDT-1d-{opening}.zip"
    stamp = datetime.combine(START, datetime.min.time(), UTC)
    bar = SimpleNamespace(close=100, high=110, low=90, quote=1_000_000)
    tape = {"BTCUSDT": {cutoff: bar}}
    receipts = {name: (cutoff, stamp, "receipt")}
    parsed = (100, 110, 90, 1_000_000)
    independent_bar = (999, *parsed[1:]) if change == "candle" else parsed
    independent_receipt = "changed" if change == "receipt" else "receipt"

    monkeypatch.setattr(pilot.observer, "limits", lambda plan: (START, END))
    monkeypatch.setattr(pilot.observer, "now", lambda: stamp)
    monkeypatch.setattr(pilot.observer, "read_daily", lambda *args: (tape, receipts))
    monkeypatch.setattr(
        pilot.independent, "daily_evidence", lambda *args: (independent_bar, stamp, independent_receipt),
    )
    with pytest.raises(ValueError, match="parser disagreement"):
        pilot.check_inputs(tmp_path, plan, cutoff)


@pytest.mark.parametrize(
    "audited_status,audited_passed,recorded_passed",
    [("AWAITING_FINAL", None, True), ("VERIFIED", False, True), ("VERIFIED", True, True),
     ("VERIFIED", False, False)],
)
def test_result_requires_independent_final_verification(cycle, audited_status, audited_passed, recorded_passed):
    cycle.day = END
    cycle.current = state("AWAITING_FINAL", next_day=END, observed=6, archives=240, chain="final")
    cycle.archives = 258
    cycle.result = state(audited_status, next_day=None, observed=6, archives=258,
                         passed=audited_passed, chain="final")
    cycle.response = {"status": "SCORED", "primary_passed": recorded_passed, "model_increment": False}
    if audited_status == "VERIFIED" and audited_passed is recorded_passed:
        assert pilot.cycle(cycle.root, observe=True) == cycle.result
    else:
        with pytest.raises(ValueError, match="different final results"):
            pilot.cycle(cycle.root, observe=True)
    assert ("fetch", cycle.forward / "market", SYMBOLS, WARMUP, END - DAY) in cycle.events
