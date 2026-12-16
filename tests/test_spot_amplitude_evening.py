"""Exercise the isolated evening observation with synthetic prices and time."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from scripts import spot_amplitude_evening as evening
from scripts import spot_amplitude_forward as fwd

BEIJING = timezone(timedelta(hours=8))
STAMP = int(datetime(2026, 12, 1, 18, tzinfo=BEIJING).timestamp() * 1000)
END = STAMP + fwd.PERIOD + fwd.M


class Clock:
    def __init__(self):
        self.t = STAMP - 3 * fwd.M
        self.healthy = True

    def now(self):
        return self.t

    def pause(self, seconds):
        self.t += max(1, round(seconds * 1000))

    def refresh(self):
        return self.healthy

    def snapshot(self):
        return {"verified": self.healthy}


@pytest.fixture
def observer(monkeypatch, tmp_path):
    clock, events = Clock(), []

    def predict(bundle, panel):
        assert panel.shape == (fwd.WARMUP, len(fwd.d.ASSETS))
        point = np.arange(panel.shape[1], dtype=float) * 10
        sd, up = np.ones_like(point), np.full_like(point, 0.8)
        return {
            name: {
                "pred": point,
                "sd": sd,
                "up": up,
                "loss": 1 - up,
                "flag": fwd.metrics.h.choose(point, sd, up),
            }
            for name in fwd.model.ARMS
        }

    def event(name, **fields):
        events.append((name, fields))

    def run(read):
        return evening.observe(tmp_path, clock, STAMP, None, event, read=read, pause=clock.pause)

    monkeypatch.setattr(fwd, "loaded", predict)
    return clock, events, run


def prices(assets, end, count, *, now_ms):
    assert now_ms >= end
    return np.repeat(np.linspace(100, 101, count)[:, None], len(assets), axis=1)


def test_single_evening_slot_preserves_timed_artifacts(tmp_path, observer):
    _, events, run = observer
    reads = []

    def read(assets, end, count, *, now_ms):
        reads.append((end, count))
        return prices(assets, end, count, now_ms=now_ms)

    assert (
        STAMP % fwd.PERIOD != 0 and datetime.fromtimestamp(END / 1000, BEIJING).strftime("%H:%M") == "22:01"
    )
    result = run(read)
    assert result["status"] == "complete" and result["issued"] == result["closed"] == 1
    assert result["execution"] == "none"
    assert reads == [(STAMP, fwd.WARMUP), (END, 241)]
    assert [name for name, _ in events if name in {"sealed_forecast", "scored"}] == [
        "sealed_forecast",
        "scored",
    ]
    prediction_path = tmp_path / f"{STAMP}-prediction.json"
    prediction = json.loads(prediction_path.read_bytes())
    outcome = json.loads((tmp_path / f"{STAMP}-outcome.json").read_bytes())
    assert STAMP <= prediction["asof"] < prediction["entry"] == STAMP + fwd.M
    assert outcome["recorded"] >= outcome["end"] == prediction["exit"] == END
    assert outcome["prediction"] == fwd.ds.digest(prediction_path)
    assert outcome["gross_bp"] == pytest.approx([100] * len(fwd.d.ASSETS))
    assert outcome["results"] == result["results"]
    assert "扣成本净额" in evening.summary(result)
    assert result["profit_verified"] is False and result["independent_of_core"] is False


@pytest.mark.parametrize("clock_unavailable", [False, True], ids=["late-start", "unverified-clock"])
def test_missing_prospective_forecast_never_reads_prices(tmp_path, observer, clock_unavailable):
    clock, _, run = observer
    clock.healthy = not clock_unavailable
    clock.t = STAMP - 3 * fwd.M if clock_unavailable else STAMP + fwd.M + 1

    def unexpected_read(*args, **kwargs):
        pytest.fail("A missed forecast cannot use past prices or backfill a label")

    result = run(unexpected_read)
    assert result["status"] == "incomplete" and result["issued"] == result["closed"] == 0
    assert result["execution"] == "none" and result["results"] is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("blocked_at", [STAMP, END], ids=["forecast", "settlement"])
def test_public_refusal_stops_without_retry_or_outcome(tmp_path, observer, blocked_at):
    _, events, run = observer
    reads = []

    def read(assets, end, count, *, now_ms):
        reads.append(end)
        if end == blocked_at:
            raise fwd.candles.PublicRefused(429)
        return prices(assets, end, count, now_ms=now_ms)

    result = run(read)
    assert result["status"] == "refused" and result["closed"] == 0
    assert result["execution"] == "none" and result["results"] is None
    assert result["issued"] == int(blocked_at == END)
    assert reads == ([STAMP, END] if blocked_at == END else [STAMP])
    assert ("venue_refused", {"status": 429}) in events
    assert not (tmp_path / f"{STAMP}-outcome.json").exists()
    assert "未完成" in evening.summary(result)


def test_readable_result_no_entries_not_treated_as_profit(tmp_path, observer):
    _, _, run = observer
    result = run(prices)
    result["results"]["new"]["books"]["signal"]["base"] = {"tickets": 0}
    message = evening.summary(result)
    assert "未触发模拟入场" in message and "22:01" in message


def test_overnight_sleep_cannot_backfill_missed_exit(tmp_path, observer):
    clock, _, run = observer
    original = clock.pause

    def sleep_after_forecast(seconds):
        original(seconds)
        if (tmp_path / f"{STAMP}-prediction.json").exists():
            clock.t = END + 60 * fwd.M

    clock.pause = sleep_after_forecast
    result = run(prices)
    assert result["issued"] == 1 and result["closed"] == 0
    assert result["gap"] == "no_outcome" and not (tmp_path / f"{STAMP}-outcome.json").exists()
