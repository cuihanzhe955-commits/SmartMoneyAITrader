"""No waiting or network. Compare the chronological live path with the closed historical grid."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import spot_amplitude_eval as accounting
from scripts import spot_amplitude_forward as fwd
from scripts import spot_amplitude_train as model
from scripts import spot_shadow_horizon_data as hd

T0 = 120000 * fwd.PERIOD
SPAN = fwd.PERIOD


def series(n):
    changes = np.random.default_rng(551).normal(0, 0.001, size=(n, 8))
    return 10 * np.exp(np.cumsum(changes, axis=0))


def test_features_match_frozen_horizon_every_slot_without_label_or_lookahead():
    bars = series(4111)
    batch = hd.panel(bars, list(fwd.d.ASSETS), False)
    for j, t in enumerate(batch["minute"][::8]):
        x, scale = fwd.online(bars[t - 915 : t + 1])
        ii = slice(j * 8, j * 8 + 8)
        np.testing.assert_allclose(x, batch["x"][ii], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(scale, batch["scale"][ii], atol=1e-9)
    bars[960:] *= 8
    np.testing.assert_array_equal(fwd.online(bars[44:960])[0], batch["x"][:8])


def test_online_peers_are_lagged():
    values = series(916)
    x, y = fwd.online(values)
    values[-1, 2] *= 2
    revised, vol = fwd.online(values)
    assert np.array_equal(x[0], revised[0]) and y[0] == vol[0]
    assert not np.array_equal(x[2], revised[2])


@pytest.mark.parametrize("length", [0, 915, 917])
def test_online_wrong_length(length):
    with pytest.raises(ValueError):
        fwd.online(series(length))


def test_slots_do_not_sneak_an_earlier_forecast():
    assert fwd.slots(T0 - 3 * fwd.M)[0] == T0
    assert fwd.slots(T0 - 3 * fwd.M + 1) == [T0 + i * SPAN for i in range(1, 5)]


class Clock:
    def __init__(self):
        self.t = T0 - 5 * fwd.M
        self.healthy = True

    def now(self):
        return self.t

    def pause(self, seconds):
        self.t += max(1, round(seconds * 1000))

    def refresh(self):
        return self.healthy

    def snapshot(self):
        return {"verified": self.healthy}


def fake_predictions(bundle, x):
    assert x.shape == (916, 8)
    point = np.arange(8, dtype=float) * 10
    values = {}
    for name in model.ARMS:
        mu = point if name in ("old", "new_raw") else point / 2
        up, dev = np.full(8, 0.8), np.ones(8)
        values[name] = {
            "pred": mu,
            "sd": dev,
            "up": up,
            "loss": np.full(8, 0.2),
            "flag": fwd.metrics.h.choose(mu, dev, up),
        }
    return values


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.setattr(fwd, "loaded", fake_predictions)
    c, actions = Clock(), []

    def event(name, **kw):
        actions.append((name, kw))

    return c, event, actions


def read(assets, end, count, *, now_ms):
    assert end <= now_ms and count in (241, 916) and len(assets) == 8
    return np.repeat(np.linspace(100.0, 101.0, count)[:, None], 8, axis=1)


def test_four_prospective_windows_and_settlement_timing(tmp_path, pilot):
    c, ev, calls = pilot
    grid = fwd.slots(c.now())
    r = fwd.observe(tmp_path, c, grid, None, ev, read=read, pause=c.pause)
    assert r["status"] == "complete" and r["closed"] == r["issued"] == 4
    assert r["scored_cases"] == 32 and r["execution"] == "none" and not r["profit_verified"]
    assert [k for k, _ in calls if k != "time_verified"] == [
        "sealed_forecast",
        "sealed_forecast",
        "scored",
        "sealed_forecast",
        "scored",
        "sealed_forecast",
        "scored",
        "scored",
    ]
    for slot in grid:
        q = json.loads((tmp_path / f"{slot}-prediction.json").read_bytes())
        assert slot <= q["asof"] < q["entry"] == slot + 60000
        label = json.loads((tmp_path / f"{slot}-outcome.json").read_bytes())
        assert label["recorded"] >= label["end"] == slot + SPAN + 60000
    original = r["results"]["old"]["books"]["signal"]
    assert original["base"]["tickets"] == 8
    assert original["base"]["net"] == pytest.approx(8 * 25 * (1.01 * 0.999 * 0.9985 / (1.001 * 1.0015) - 1))
    assert original["stress"]["net"] < original["base"]["net"]
    assert r["results"]["new"]["books"]["signal"]["base"]["net"] is None
    assert r["results"]["new"]["books"]["signal"]["base"]["drawdown_pct"] is None


def test_sleep_gap_never_creates_historical_predictions(tmp_path, pilot):
    c, ev, _ = pilot
    grid = fwd.slots(c.now())
    c.t = grid[1] + 2 * fwd.M
    r = fwd.observe(tmp_path, c, grid, None, ev, read=read, pause=c.pause)
    assert r["status"] == "incomplete" and r["closed"] == 2
    assert r["observed"] == grid[2:]
    assert all(not (tmp_path / f"{s}-prediction.json").exists() for s in grid[:2])


def test_failed_clock_never_reads_or_fabricates(tmp_path, pilot):
    c, ev, _ = pilot
    c.healthy = False
    r = fwd.observe(
        tmp_path, c, fwd.slots(c.now()), None, ev, read=lambda *a, **k: pytest.fail(), pause=c.pause
    )
    assert r["results"] is None and r["closed"] == r["issued"] == 0
    assert not list(tmp_path.iterdir())


def test_late_network_result_cannot_backdate_forecast(tmp_path, pilot):
    c, ev, _ = pilot

    def slow(*args, **kwargs):
        c.pause(60)
        return read(*args, **kwargs)

    r = fwd.observe(tmp_path, c, fwd.slots(c.now()), None, ev, read=slow, pause=c.pause)
    assert r["issued"] == 0 and r["status"] == "incomplete"
    assert not list(tmp_path.glob("*prediction*"))


def test_corrupted_prediction_blocked_before_read(tmp_path, pilot):
    c, ev, _ = pilot
    c.t = T0 + 3000
    token = fwd.forecast(tmp_path, c, T0, None, read, ev)
    path = tmp_path / f"{T0}-prediction.json"
    path.write_bytes(path.read_bytes() + b" ")
    c.t = T0 + SPAN + 70000
    with pytest.raises(ValueError, match="different forecast"):
        fwd.settle(tmp_path, c, T0, token, None, lambda *a, **k: pytest.fail(), ev)


def test_denial_is_terminal_not_an_excuse_to_retry(tmp_path, pilot):
    c, ev, calls = pilot

    def denied(*a, **kw):
        raise fwd.candles.PublicRefused(429)

    r = fwd.observe(tmp_path, c, fwd.slots(c.now()), None, ev, read=denied, pause=c.pause)
    assert (
        r["status"] == "refused" and len(r["gaps"]) == 4 and calls[-1] == ("venue_refused", {"status": 429})
    )


def test_lost_label_does_not_corrupt_next_interval(tmp_path, pilot):
    c, ev, _ = pilot

    def gap(assets, end, count, *, now_ms):
        if end == T0 + SPAN + fwd.M:
            raise ValueError("missing minute")
        return read(assets, end, count, now_ms=now_ms)

    r = fwd.observe(tmp_path, c, fwd.slots(c.now()), None, ev, read=gap, pause=c.pause)
    assert r["status"] == "incomplete" and r["issued"] == 4 and r["closed"] == 3
    assert r["gaps"] == {T0: "no_outcome"}


def test_altered_truth_rejected():
    a = fake_predictions(None, series(916))
    with pytest.raises(ValueError, match="label leakage"):
        accounting.paired(a, np.ones(8), np.zeros(8, bool), np.array([T0]), np.ones((1, 241, 8)))


def test_overlapping_path_rejected():
    with pytest.raises(ValueError, match="grid"):
        accounting.paired({}, np.ones(16), np.zeros(16, bool), np.array([T0, T0 + 1]), np.ones((2, 241, 8)))


def test_tie_does_not_choose_alphabetical_winner():
    arm = fake_predictions(None, series(916))
    arm["new"]["pred"][:] = 0
    _, b = accounting.paired(arm, np.zeros(8), np.zeros(8, bool), np.array([T0]), np.ones((1, 241, 8)))
    assert not b["new_rank"] and not b["old_rank"]


def test_transport_retry_has_fixed_limit(tmp_path, pilot):
    c, ev, calls = pilot

    def interrupted(*a, **kw):
        raise RuntimeError("public candle request failed")

    c.t = T0
    with pytest.raises(RuntimeError, match="failed"):
        fwd.retry_read(
            fwd.d.ASSETS,
            T0,
            916,
            now_ms=T0,
            clock=c,
            deadline=T0 + 50000,
            event=ev,
            read=interrupted,
            pause=c.pause,
        )
    assert [n for n, _ in calls] == ["public_interrupted", "public_interrupted"]


def test_event_journal_is_newline_separated(tmp_path):
    with (tmp_path / "journal").open("xb") as f:
        writer = fwd.event_writer(f)
        writer("one", step=1)
        writer("two", step=2)
    assert [json.loads(s)["stage"] for s in (tmp_path / "journal").read_bytes().splitlines()] == [
        "one",
        "two",
    ]


@pytest.mark.parametrize(
    "failure,transient", [(TimeoutError, True), (ConnectionError, True), (ValueError, False)]
)
def test_public_clock_classifies_transport_and_disarms(failure, transient):
    clk = fwd.PublicClock()
    assert clk.refresh(lambda h, ctx: (100, -2331))
    assert clk.ready() and clk.snapshot()["verified"]

    def fail(host, context):
        raise failure()

    assert clk.refresh(fail) is False
    assert clk.interrupted is transient
    assert not clk.ready() and not clk.snapshot()["verified"]


def test_time_disagreement_not_a_transport_failure():
    clk = fwd.PublicClock()
    assert not clk.refresh(lambda h, ctx: (200, -2100 if h.startswith("demo") else -2601))
    assert not clk.interrupted and not clk.snapshot()["verified"]


def test_transient_clock_refresh_rechecks_quorum_only_before_cutoff(tmp_path, pilot):
    c, ev, events = pilot
    c.interrupted = True
    counter = iter([False, True, True, True, True, True])
    c.refresh = lambda: next(counter)
    r = fwd.observe(tmp_path, c, fwd.slots(c.now()), None, ev, read=read, pause=c.pause)
    assert r["closed"] == 4
    assert [k for k, _ in events[:2]] == ["time_rejected", "time_verified"]
