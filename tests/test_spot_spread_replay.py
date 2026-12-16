"""Paired clocks, full cost arithmetic and fail-closed stage boundaries."""

import ssl
from datetime import UTC, datetime

import numpy as np
import pytest

from scripts import spot_spread_eval as ev
from scripts import spot_spread_model as model
from scripts import spot_spread_policy as policy
from scripts import spot_spread_run as run


def plan():
    return {
        "recent_start_ms": ev.fit.day.START,
        "recent_decisions_utc": [
            "2026-12-15T12:00:00+00:00",
            "2026-12-15T16:00:00+00:00",
        ],
    }


def test_supplement_is_after_day_cutoff_with_all_future_closes():
    start, where = ev.offsets(plan(), "recent", 7200)
    dates = [
        datetime.fromtimestamp((start + int(i) * 60000) / 1000, UTC) for i in where
    ]
    assert [d.isoformat() for d in dates] == plan()["recent_decisions_utc"]
    assert where[-1] + 720 < 7200
    assert where[0] - 1 >= 4320
    with pytest.raises(ValueError):
        ev.offsets(plan(), "recent", 7140)
    wrong = plan()
    wrong["recent_decisions_utc"][0] = "2026-12-15T08:00:00+00:00"
    with pytest.raises(ValueError):
        ev.offsets(wrong, "recent", 7200)


def test_pair_is_target_specific_and_return_costs_round_trip():
    gross = np.array([300, -50, 950, 200, -950, 100, 20, -25], float)
    target = model.labels(gross)
    assert np.allclose(target[:, 1] * model.UNIT, model.old.after_cost(gross))
    assert np.allclose(
        gross, model.gross_from_net(target[:, 1] * model.UNIT), atol=1e-4, rtol=0
    )
    assert model.gross_from_net(target[:, 1]).dtype == np.float64
    np.testing.assert_allclose(
        gross, model.gross_from_net(model.old.after_cost(gross)), atol=1e-9, rtol=0
    )
    assert np.array_equal(target[:, 0] > 0, model.old.after_cost(gross) > 0)
    np.testing.assert_allclose(target[0, 3] * model.UNIT, 49.0)
    with pytest.raises(ValueError):
        model.labels(gross[:7])
    with pytest.raises(ValueError):
        model.decode([np.full((8, 7), np.nan)])


def test_same_moment_cannot_see_scores_or_outcomes_from_the_future():
    t = np.arange(60, dtype=np.int64) * 4 * policy.HOUR
    paths = np.ones((len(t), 721, 8))
    paths[:, -1] = 1.02
    v = {
        "swing_truth": np.full(8 * len(t), 200.0),
        "tide_pred": np.full(8 * len(t), 180.0),
        "anchor_pred": np.full(8 * len(t), -40.0),
        "spread_pred": np.full(8 * len(t), 140.0),
    }
    bank, route, counts, votes = policy.matured(t, paths, v)
    changed = paths.copy()
    cutoff = 49
    late = t + 721 * 60000 > t[cutoff]
    changed[late, -1] = 0.6
    truth = np.where(late.repeat(8), -4000.0, v["swing_truth"])
    later = policy.matured(t, changed, {**v, "swing_truth": truth})
    for key in bank:
        np.testing.assert_array_equal(
            bank[key][: cutoff + 1], later[0][key][: cutoff + 1]
        )
    for a, b in zip((route, counts, votes), later[1:], strict=True):
        np.testing.assert_array_equal(a[: cutoff + 1], b[: cutoff + 1])


def test_only_history_stages_have_network():
    for name, module, action, _ in run.STAGES:
        source = run.command(name, module, action)
        assert ("sys.addaudithook(_offline)" in source) == (
            not name.endswith("-history")
        )
        assert "_worker(False)" in source
    with pytest.raises(ValueError):
        run.command("monthly-history", "fit", "run()")


def test_transient_retry_does_not_retry_integrity_or_certificate_failures(monkeypatch):
    monkeypatch.setattr(ev, "retained", lambda: ({}, None, None))
    calls = []
    pauses = []

    def temporary(plan):
        calls.append(plan)
        if len(calls) < 3:
            raise ValueError("spread archive unavailable at test") from TimeoutError()

    monkeypatch.setattr(ev.fit.archives, "fetch", temporary)
    monkeypatch.setattr(run.time, "sleep", pauses.append)
    run.fetch(False)
    assert len(calls) == 3 and pauses == [10, 20]
    for error in (ssl.SSLCertVerificationError(), ValueError("pin")):

        def invalid(plan, error=error):
            raise ValueError("spread archive unavailable at test") from error

        monkeypatch.setattr(ev.fit.archives, "fetch", invalid)
        with pytest.raises(ValueError):
            run.fetch(False)
        assert pauses == [10, 20]


def test_unreconciled_price_or_clock_does_not_score():
    t = np.array([0], np.int64)
    paths = np.ones((1, 721, 8))
    v = {"timestamp": t.repeat(8), "swing_truth": np.zeros(8)}
    with pytest.raises(ValueError, match="disagreement"):
        ev.compare({}, (t, paths, v), (t, paths * 2))
    with pytest.raises(ValueError, match="disagreement"):
        ev.compare({}, (t, paths, v), (t + 60000, paths))
    with pytest.raises(ValueError, match="label"):
        ev.compare({}, (t, paths, {**v, "swing_truth": np.ones(8)}), (t, paths))
