"""The E-stage public-market fixture must publish a completed bar for the session clock."""

from types import SimpleNamespace

import pytest
from e_stage_browser import fixture_candles

from challenge import clock
from market.feeds import START, historical
from strategy.rules import analyze


@pytest.mark.parametrize("fraction", [0, 0.5, 0.9867318, 0.999999])
@pytest.mark.parametrize("second", [0, 1, 16, 59])
def test_closed_fixture_is_valid_across_session_anchor_rounding(monkeypatch, fraction, second):
    minute = 1_797_170_460
    wall = minute + second + 0.13
    start = minute - 30
    state = {
        "start": start,
        "anchor": start + fraction,
        "deadline": start + 86400,
        "config": {"speed": 1},
    }
    monkeypatch.setattr(clock, "time", SimpleNamespace(time=lambda: wall))
    now = clock.market_time(state)
    source = historical(START)["BTC"]
    candles = fixture_candles(source, wall)
    assert len(candles) == len(source) == 240
    closed = [(ms // 1000 + 60, o, h, low, c, v * c) for ms, o, h, low, c, v in candles]
    assert all(row[0] % 60 == 0 for row in closed)
    assert 0 <= now - closed[-1][0] <= 60
    assert closed[-1][5] == pytest.approx(source[-1][5])
    config = {"frame": 1, "trend": 5, "weights": [1] * 5, "preset": "综合狂飙"}
    assert analyze(closed, now, config)["price"] == pytest.approx(100)
    if int(wall) > now:
        # The previous fixture closed at the wall-clock second, one ahead of the scan.
        future = [(r[0] - closed[-1][0] + int(wall), *r[1:]) for r in closed]
        with pytest.raises(ValueError, match="行情过期"):
            analyze(future, now, config)
