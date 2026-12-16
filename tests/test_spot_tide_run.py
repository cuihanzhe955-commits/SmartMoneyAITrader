"""Focused offline checks for the immutable holdout and resource gates."""

import ssl
from datetime import UTC, datetime

import numpy as np
import pytest

from scripts import spot_tide_archives as monthly
from scripts import spot_tide_day as day
from scripts import spot_tide_fit as fit
from scripts import spot_tide_run as launcher
from scripts import spot_tide_supplement as extra


def test_archive_scope_is_disjoint_and_daily_date_is_not_pooled():
    p = fit.plan()
    names = monthly.sources(p)
    assert len(names) == 112 and len(set(names.values())) == 112
    assert tuple(p["assets"]) == monthly.ASSETS == day.ASSETS
    assert not set(p["targets"]) & set(fit.prior.plan()["assets"])
    assert len(p["months"]) == 14 and p["months"][-1] == "2026-11"
    assert tuple(p["days"]) == day.DAYS and p["days"][-1] == "2026-12-15"
    assert not any(p["permissions"].values())
    for field in ("months", "assets", "targets"):
        with pytest.raises(ValueError):
            monthly.sources({**p, field: list(reversed(p[field]))})


def test_reject_new_score_with_inconsistent_probabilities():
    raw = {k: np.full(8, 0.5) for k in ("pred", "market_up", "win", "stress_win", "up")}
    raw["market_up"][1] = 0.25
    with pytest.raises(ValueError, match="market probabilities"):
        fit.model.assess(raw, (None, None, np.arange(8.0)))


def test_cooling_is_bounded_never_treats_missing_probe_as_ready(monkeypatch):
    waits = []
    monkeypatch.setattr(fit.time, "sleep", waits.append)
    reports = iter([(False, "hot"), (False, "busy"), (True, "ok")])
    g = fit.CoolingWindow(lambda: next(reports), seconds=12)
    assert g() == (True, "ok") and waits == [5, 5]
    g.probe = lambda: (False, "telemetry unavailable")
    with pytest.raises(ValueError, match="GPU still"):
        g()
    assert sum(waits) == pytest.approx(12)
    assert g.remaining == 0


def test_public_transport_can_retry_but_never_downgrade_tls(monkeypatch):
    delays = []
    monkeypatch.setattr(launcher.time, "sleep", delays.append)

    def problem():
        raise ValueError(
            "tide archive unavailable at fixed source"
        ) from ssl.SSLEOFError()

    monkeypatch.setattr(fit, "fetch", problem)
    with pytest.raises(ValueError):
        launcher.fetch_retry()
    assert delays == [10, 20]
    delays.clear()

    def forbidden():
        raise ValueError(
            "tide archive unavailable at fixed source"
        ) from ssl.SSLCertVerificationError()

    monkeypatch.setattr(fit, "fetch", forbidden)
    with pytest.raises(ValueError):
        launcher.fetch_retry()
    assert not delays


def test_day_feedback_excludes_context_and_old_rows_exactly():
    hour = 3600000
    start = int(datetime(2026, 12, 15, tzinfo=UTC).timestamp() * 1000)
    day_times = start + np.arange(3) * 4 * hour
    t = start + np.array([-28 * 24 - 8, -28 * 24 + 4, -24, -20]) * hour
    raw = np.full((4, 8), 300.0)
    raw[:, [2, 4]] = 9000
    history = {
        "timestamp": t.repeat(8),
        "tide_pred": raw.ravel(),
        "swing_truth": np.zeros(32),
    }
    offsets = extra.delayed(history, day_times, "tide_pred")
    np.testing.assert_allclose(offsets, [600 / 16, 600 / 16, 300 / 15])
    future = {**history, "timestamp": np.repeat(np.r_[t[:-1], start - 12 * hour], 8)}
    with pytest.raises(ValueError, match="disjoint day"):
        extra.delayed(future, day_times, "tide_pred")
