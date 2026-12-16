"""Economics, timing, and network failure boundaries of the offline peer experiment."""

import ssl
from http.client import IncompleteRead

import numpy as np
import pytest

from scripts import spot_peer_fit as fit
from scripts import spot_peer_policy as policy
from scripts import spot_peer_run as launch


def ticket(i, value, asset="A"):
    return {
        "arm": "adaptive",
        "level": "base",
        "time": i,
        "entry_ms": i + 60_000,
        "exit_ms": i + 721 * 60_000,
        "week": f"2026-W{1 + i // 2:02d}",
        "asset": asset,
        "net": value,
        "spent": 25.0,
    }


def test_total_vs_paired_week():
    old = [ticket(k, v) for k, v in enumerate([4, 3, -1, -1, 1])]
    new = [
        {**ticket(k, v, "B"), "original": "A", "options": 2}
        for k, v in enumerate([4.2, 2.7, 0, -0.3, 0.95])
    ]
    got = policy.paired(old + [dict(old[0], level="stress")], new, "base")
    assert got["net_gain"] == pytest.approx(1.55)
    assert got["gain_without_strongest_week"] == pytest.approx(-0.15)
    assert got["strongest_week"] == "2026-W02"
    assert got["changed"] == 5 and got["weeks"] == 3


@pytest.mark.parametrize(
    "change",
    [
        {"entry_ms": 2},
        {"exit_ms": 5},
        {"spent": 30},
        {"week": "bad"},
        {"original": "wrong"},
        {"net": 0.1},
        {"asset": "B", "options": 1},
    ],
)
def test_unmatched_or_changed_forced_trade_refused(change):
    old = ticket(1, 1)
    with pytest.raises(ValueError):
        policy.paired([old], [{**old, "original": "A", "options": 1, **change}], "base")


def test_no_opportunity_and_one_week_not_evidence():
    assert policy.paired([], [], "base")["gain_without_strongest_week"] is None
    old = ticket(2, 0.05)
    pair = policy.paired([old], [dict(old, original="A", options=1)], "base")
    assert pair["changed"] == 0 and pair["gain_without_strongest_week"] is None


def test_ranker_cannot_override_cost_safety_or_position(monkeypatch):
    t = np.arange(4) * 240 * 60000
    pred = np.full(32, 80.0)
    allowed = np.zeros((4, 8), dtype=bool)
    allowed[:, [0, 1, 3]] = True
    source = np.zeros_like(allowed)
    source[[0, 3], 0] = True
    margin = np.ones_like(pred)
    margin[3] = 0
    rank = np.arange(32, dtype=float)
    v = {"anchor_pred": pred, "peer_rank": rank}
    monkeypatch.setattr(
        policy.anchor,
        "select",
        lambda *_: (None, None, margin, source, allowed.ravel()),
    )
    _, _, _, flags, mask = policy.permitted(v, t, np.zeros(4))
    assert not mask[0, 3] and flags[0, 1] and flags[3, 3] and flags.sum() == 2
    assert np.array_equal(source.any(1), flags.any(1))


@pytest.mark.parametrize(
    "cause,retries",
    [
        (IncompleteRead(b""), 2),
        (TimeoutError(), 2),
        (ssl.SSLCertVerificationError(), 0),
        (ValueError("checksum mismatch"), 0),
    ],
)
def test_transport_retries_are_bounded_and_never_accept_bad_hash(
    monkeypatch, cause, retries
):
    calls = []

    def fail():
        calls.append(True)
        raise ValueError("peer archive unavailable at test") from cause

    monkeypatch.setattr(fit, "fetch", fail)
    backoff = []
    monkeypatch.setattr(launch.time, "sleep", backoff.append)
    with pytest.raises(ValueError):
        launch.fetch_retry()
    assert len(calls) == retries + 1 and backoff == [10, 20][:retries]
