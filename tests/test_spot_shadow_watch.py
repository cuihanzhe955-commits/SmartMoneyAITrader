"""Synthetic checks for the offline shadow observer's timing and diagnostics."""

from math import exp

import pytest

from scripts.spot_shadow_data import MINUTE
from scripts.spot_shadow_watch import Mentor, alive, mix, shock_state


SLOT = 100
SYMBOL = "BTCUSDT"
THRESHOLDS = {
    "jump_bp": 40,
    "mad_multiple": 4,
    "spread_bp": 20,
    "spread_multiple": 4,
    "breadth_bp": 25,
    "breadth_fraction": 0.6,
    "min_peers": 5,
}
MENTOR_CONFIG = {
    "block_minutes": 6,
    "finalize_ms": 330_000,
    "loss_bp": 20,
    "min_group": 5,
    "temperature": 0.5,
}


def book(slot, mid=100.0, half_spread=0.01, offset=1_000):
    return {
        "time": slot * MINUTE + offset,
        "mid": mid,
        "bid": mid - half_spread,
        "ask": mid + half_spread,
    }


def shock_index(peer_mids):
    index = {(SYMBOL, slot): book(slot) for slot in range(SLOT - 16, SLOT + 1)}
    for number, mid in enumerate(peer_mids):
        peer = f"PEER{number}"
        index[peer, SLOT - 2] = book(SLOT - 2)
        index[peer, SLOT - 1] = book(SLOT - 1, mid)
    return index


def test_shock_flags_broad_decline_at_breadth_threshold():
    index = shock_index([99.5, 99.6, 99.7, 100.0])
    state = shock_state(index, SYMBOL, SLOT, THRESHOLDS)
    assert state["flags"] == ["broad_selloff"]
    assert state["peers"] == 5
    assert state["falling"] == 3


def test_shock_flags_jump_and_wide_spread_independently():
    index = shock_index([100.0] * 4)
    index[SYMBOL, SLOT] = book(SLOT, mid=99.0)
    state = shock_state(index, SYMBOL, SLOT, THRESHOLDS)
    assert state["flags"] == ["jump"]
    assert state["move_bp"] == pytest.approx(-100)

    index[SYMBOL, SLOT] = book(SLOT, half_spread=0.5)
    state = shock_state(index, SYMBOL, SLOT, THRESHOLDS)
    assert state["flags"] == ["spread"]
    assert state["spread_bp"] == pytest.approx((100.5 / 99.5 - 1) * 10_000)


def test_shock_does_not_treat_thin_coverage_as_a_broad_selloff():
    index = shock_index([99.5, 99.6, 99.7, 99.4])
    index["PEER3", SLOT - 2] = book(SLOT - 2, offset=0)
    index["PEER3", SLOT - 1] = book(SLOT - 1, 99.4, offset=50_000)
    state = shock_state(index, SYMBOL, SLOT, THRESHOLDS)
    assert state["flags"] == ["thin_context"]
    assert (state["peers"], state["falling"]) == (4, 3)


def test_shock_uses_prior_peer_quotes_only():
    index = shock_index([100.0] * 4)
    baseline = shock_state(index, SYMBOL, SLOT, THRESHOLDS)
    for number in range(4):
        peer = f"PEER{number}"
        index[peer, SLOT] = book(SLOT, mid=90, offset=500)
        index[peer, SLOT + 1] = book(SLOT + 1, mid=80)
    index["NEW", SLOT] = book(SLOT)
    index["NEW", SLOT + 1] = book(SLOT + 1, mid=80)
    assert shock_state(index, SYMBOL, SLOT, THRESHOLDS) == baseline
    for number in range(4):
        index[f"PEER{number}", SLOT - 1] = book(SLOT - 1, mid=99)
    assert shock_state(index, SYMBOL, SLOT, THRESHOLDS)["flags"] == ["broad_selloff"]


def mentor():
    return Mentor({"future_from": SLOT * MINUTE}, MENTOR_CONFIG)


def add_group(observer, n=5, slot=SLOT):
    outcomes = []
    for number in range(n):
        symbol = f"ASSET{number}"
        source = slot * MINUTE + 1_000
        observer.register(
            {
                "slot": slot,
                "symbol": symbol,
                "source_time": source,
                "sealed_at": source + 500,
                "tcn": 0.001,
                "raw": -0.002,
            }
        )
        outcomes.append((symbol, 0.001, source + 300_000))
    return outcomes


def test_mentor_starts_equal_and_settles_once_strictly_after_finalization():
    observer = mentor()
    outcomes = add_group(observer)
    end = SLOT * MINUTE + MENTOR_CONFIG["finalize_ms"]
    calls = []

    def fetch(slot, cutoff):
        calls.append((slot, cutoff))
        return outcomes

    assert mix(observer.loss) == pytest.approx([1 / 3] * 3)
    assert observer.settle(end - 1, fetch) == []
    assert observer.settle(end, fetch) == []
    assert calls == []
    (update,) = observer.settle(end + 1, fetch)
    normalizer = 1 + exp(-0.5) + exp(-0.25)
    assert (update["slot"], update["end"], update["n"], update["used"]) == (SLOT, end, 5, True)
    assert update["weights"] == pytest.approx(
        [1 / normalizer, exp(-0.5) / normalizer, exp(-0.25) / normalizer]
    )
    assert observer.settle(end + 2, fetch) == []
    assert calls == [(SLOT, end)]
    assert observer.used == 1


def test_mentor_rejects_duplicate_forecast_registration():
    observer = mentor()
    add_group(observer, n=1)
    with pytest.raises(ValueError, match="duplicate mentor observation"):
        add_group(observer, n=1)


def test_mentor_does_not_update_on_four_matched_labels():
    observer = mentor()
    outcomes = add_group(observer, n=4)
    end = SLOT * MINUTE + MENTOR_CONFIG["finalize_ms"]
    outcomes.append(("UNREGISTERED", 0.001, end - 1))

    (update,) = observer.settle(end + 1, lambda *_: outcomes)
    assert update["n"] == 4
    assert update["used"] is False
    assert update["weights"] == pytest.approx([1 / 3] * 3)
    assert observer.used == 0


def test_mentor_rejects_a_label_at_the_finalization_cutoff():
    observer = mentor()
    symbol, actual, _ = add_group(observer, n=1)[0]
    end = SLOT * MINUTE + MENTOR_CONFIG["finalize_ms"]

    with pytest.raises(ValueError, match="noncausal target"):
        observer.settle(end + 1, lambda *_: [(symbol, actual, end)])
    assert observer.used == 0
    assert mix(observer.loss) == pytest.approx([1 / 3] * 3)


def test_mentor_skips_off_schedule_slots():
    observer = mentor()
    off_schedule = add_group(observer, slot=SLOT + 1)
    on_schedule = add_group(observer, slot=SLOT + MENTOR_CONFIG["block_minutes"])
    calls = []

    def fetch(slot, _):
        calls.append(slot)
        return {SLOT + 1: off_schedule, SLOT + 6: on_schedule}.get(slot, [])

    end = (SLOT + 6) * MINUTE + MENTOR_CONFIG["finalize_ms"]
    updates = observer.settle(end + 1, fetch)
    assert calls == [SLOT, SLOT + 6]
    assert [(update["n"], update["used"]) for update in updates] == [(0, False), (5, True)]


def test_mentor_rejects_duplicate_labels_before_counting_coverage():
    observer = mentor()
    outcomes = add_group(observer, n=4)
    end = SLOT * MINUTE + MENTOR_CONFIG["finalize_ms"]

    with pytest.raises(ValueError, match="duplicate mentor label"):
        observer.settle(end + 1, lambda *_: outcomes + outcomes[:1])
    assert observer.used == 0
    assert mix(observer.loss) == pytest.approx([1 / 3] * 3)


def test_alive_requires_the_expected_running_desk():
    now = 1_000_000
    service = {"phase": "running", "last_step": now, "last_check": now}
    status = {"running": True, "pid": 42, "ts": now, "demo_service": service}
    assert alive(status, now, {"desk": 42})
    assert not alive(status, now, {"desk": 43})
    assert not alive(status | {"running": False}, now, {"desk": 42})
    assert not alive(status | {"demo_service": service | {"phase": "paused"}}, now, {"desk": 42})


def test_alive_checks_each_timestamp_and_rejects_future_or_noninteger_values():
    now = 1_000_000
    desk = {"desk": 42}
    service = {"phase": "running", "last_step": now - 30_000, "last_check": now - 90_000}
    status = {"running": True, "pid": 42, "ts": now - 20_000, "demo_service": service}
    assert alive(status, now, desk)
    assert not alive(status | {"ts": now - 20_001}, now, desk)
    for key, age in [("last_step", 30_001), ("last_check", 90_001)]:
        assert not alive(status | {"demo_service": service | {key: now - age}}, now, desk)
    assert alive(status | {"ts": now + 1_000}, now, desk)
    assert not alive(status | {"ts": now + 1_001}, now, desk)
    assert not alive(status | {"ts": float(now)}, now, desk)
