"""The local renderer sees no credentials, exchange identifiers or stale profits."""

import json

import pytest

from scripts import spot_desk_view as desk
from scripts.spot_demo_market import utc_day
from scripts.spot_demo_runner import Controller

NOW = 1_790_000_000_000
SYMBOL = "BTCUSDT"


@pytest.fixture
def state(tmp_path):
    data = Controller(tmp_path).snapshot()
    data["account"].update(connected=True, uid="private", api_key="private")
    data["weekly"] = {"decision": str(utc_day(NOW)), "model": "private", "targets": {SYMBOL: 50}}
    data["learned"] = {"key": "private", "trained": 12}
    data["quotes"][SYMBOL] = {
        "symbol": SYMBOL,
        "ts": NOW,
        "bid": 100,
        "ask": 100.05,
        "quote_volume": 2_000_000,
    }
    data["trades"] = {"demo": [{"ts": NOW, "id": "private", "owner": "private", "qty": "1"}]}
    data["book"] = {"inventory": {SYMBOL: "1"}, "nav": 10000, "owner": "private"}
    return data


def test_renderer_only_has_allowed_fields(state):
    result = desk.project(state, NOW)
    assert "private" not in json.dumps(result)
    assert result["book"]["nav"] == 10000 and result["learned"]["trained"] == 12
    assert result["trades"]["demo"] == [{"ts": NOW, "qty": "1"}]
    expected = 1.0005 * 1.0015 * 1.001 / (0.9985 * 0.999) - 1
    assert result["indicative_cost"][SYMBOL] == pytest.approx(expected)
    state["account"]["connected"] = False
    result = desk.project(state, NOW)
    assert "demo" not in result["trades"] and result["book"] == {}


def test_execution_projection_excludes_untrusted_details(state):
    state["demo_service"] = {
        "phase": "unconfirmed",
        "last_step": NOW - 45000,
        "read_retries": 1,
        "last_halt": "private",
        "anything_else": "private",
    }
    assert desk.project(state, NOW)["demo_service"] == {
        "phase": "unconfirmed",
        "last_step": NOW - 45000,
        "read_retries": 1,
    }


def test_expired_weekly_cannot_be_presented_as_today(state):
    result = desk.project(state, NOW + 86_400_000)
    assert result["weekly"] == result["learned"] == result["indicative_cost"] == {}
    assert result["book"]["stale"] and result["book"]["nav"] is None


@pytest.mark.parametrize("problem", [{"unpriced": ["BNB"]}, {"uncertain": 1}, {"valued_at": NOW - 6001}])
def test_uncertain_money_hidden(state, problem):
    state["book"].update(problem)
    assert desk.project(state, NOW)["book"]["nav"] is None


def test_chart_cache_never_relabels_old_or_future_points(tmp_path, monkeypatch):
    session = Controller(tmp_path)
    view = desk.ViewModel(session)
    calls = []
    now = [NOW]

    def load(symbol, stamp):
        calls.append((symbol, stamp))
        if len(calls) == 3:
            raise ValueError("sensitive error")
        return {"points": [[stamp, 100]]}

    monkeypatch.setattr(view.history, "read", load)
    monkeypatch.setattr(desk, "millis", lambda: now[0])
    first = json.loads(view.render("NOT_LISTED"))
    assert first["selected"] == SYMBOL and first["history"]["points"] == [[NOW, 100]]
    assert json.loads(view.render(SYMBOL)) == first
    assert len(calls) == 1
    assert json.loads(view.render("ETHUSDT"))["selected"] == "ETHUSDT" and len(calls) == 2
    now[0] -= 3000
    failed = json.loads(view.render(SYMBOL))
    assert "history" not in failed and failed["history_error"] and "sensitive" not in str(failed)
    assert json.loads(view.render(SYMBOL))["history"]["points"] == [[now[0], 100]]
