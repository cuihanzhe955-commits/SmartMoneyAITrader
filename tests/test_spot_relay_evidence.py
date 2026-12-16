"""Prevent cohort, clock, and authorization drift during fixed-schedule research."""

from datetime import UTC, datetime

import numpy as np
import pytest

from scripts import spot_relay_archives as archive
from scripts import spot_relay_day as day
from scripts import spot_relay_eval as ev
from scripts import spot_relay_policy as policy
from scripts import spot_relay_run as run


def recent():
    return {
        "recent_start_ms": day.START,
        "recent_decisions_utc": ["2026-12-15T20:00:00+00:00"],
    }


def test_single_recent_clock_requires_complete_final_minute():
    p = recent()
    start, idx = ev.offsets(p, "recent", 7200)
    assert idx.tolist() == [6479]
    assert (
        start + int(idx[0]) * 60000
        == int(datetime(2026, 12, 15, 20, tzinfo=UTC).timestamp()) * 1000
    )
    assert start + (int(idx[0]) + 721) * 60000 == day.END
    chunks = [q for q in day.CHUNKS if q.symbol == day.ASSETS[0]]
    assert [c.start for c in chunks] == list(range(day.START, day.END, 720 * 60000))
    assert len(day.CHUNKS) == 80
    assert {c.symbol for c in day.CHUNKS} == set(archive.ASSETS)
    for n in [7199, 7201]:
        with pytest.raises(ValueError):
            ev.offsets(p, "recent", n)
    with pytest.raises(ValueError):
        ev.offsets(
            {**p, "recent_decisions_utc": ["2026-12-15T16:00:00+00:00"]}, "recent", 7200
        )


def test_only_declared_monthly_archives_and_context_are_accepted():
    p = {
        "months": list(archive.MONTHS),
        "assets": list(archive.ASSETS),
        "targets": list(archive.TARGETS),
    }
    files = archive.sources(p)
    assert len(files) == 112
    assert sum(path.parent == archive.ROOT / "public" for path in files.values()) == 84
    assert set(p["targets"]) == {
        "ENJUSDT",
        "SUIUSDT",
        "IOTXUSDT",
        "MINAUSDT",
        "ONTUSDT",
        "RVNUSDT",
    }
    assert [p["assets"][k] for k in (2, 4)] == ["BTCUSDT", "ETHUSDT"]
    for key in p:
        with pytest.raises(ValueError):
            archive.sources({**p, key: p[key][::-1]})


def test_execution_disabled_and_network_confined_to_history():
    for stage, module, action, _ in run.STAGES:
        cmd = run.command(stage, module, action)
        assert ("sys.addaudithook(_offline)" in cmd) == (not stage.endswith("-history"))
        assert "spot_relay_" in cmd
    with pytest.raises(ValueError):
        run.command("train", "fit", "other()")
    with pytest.raises(ValueError):
        day._binding(
            {
                **recent(),
                "recent_minutes": 7200,
                "assets": list(day.ASSETS),
                "permissions": {"trade": True},
            }
        )


def test_reranking_does_not_let_end_of_path_data_override_forecast(monkeypatch):
    t = np.array([0, 43200000], dtype=np.int64)
    allowed = np.zeros((2, 8), bool)
    allowed[0, [0, 1]] = True
    allowed[1, 5] = True
    original = allowed.copy()
    original[0, 1] = False
    positive = np.full((2, 8), 150.0)

    def baseline(*_):
        return {"peer": (original, allowed, positive, positive)}

    monkeypatch.setattr(policy.original, "positions", baseline)
    v = {
        k: np.zeros(16)
        for k in ("relay_relative", "spread_relative", "relay_tail", "spread_tail")
    }
    v["relay_relative"][0] = 100
    v["relay_tail"][0] = 0.5
    v["spread_relative"][0] = 1
    v["swing_truth"] = np.full(16, 9999.0)
    one = policy.positions(t, {}, v)
    v["swing_truth"][:] = -9999.0
    two = policy.positions(t, {}, v)
    for key in one:
        np.testing.assert_array_equal(one[key][0], two[key][0])
    np.testing.assert_array_equal(one["rank_only"][0], original)
    np.testing.assert_array_equal(np.argwhere(one["relay"][0]), [[0, 1], [1, 5]])
    v["relay_tail"][0] = 1.2
    with pytest.raises(ValueError):
        policy.positions(t, {}, v)


def test_disagreeing_ledger_is_refused_before_scoring():
    t = np.array([0], np.int64)
    paths = np.ones((1, 721, 8))
    v = {"timestamp": t.repeat(8), "swing_truth": np.zeros(8)}
    wrong = paths.copy()
    wrong[:, 360, 2] = 2
    with pytest.raises(ValueError, match="price or timestamp"):
        ev.compare({}, (t, paths, v), (t, wrong))
    v["swing_truth"][3] = 0.5
    with pytest.raises(ValueError, match="label"):
        ev.compare({}, (t, paths, v), (t, paths))
