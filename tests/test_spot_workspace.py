"""Exercises the local launcher and read model with synthetic state only."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from scripts.spot_demo_quotes import parse_stream, parse_tickers
from scripts.spot_desk_metrics import PaperMarks
from terminal import api

WORKSPACE = "/api/spot-workspace"
LOCAL_URL = "http://127.0.0.1:40600"
HEADERS = {"origin": LOCAL_URL, "content-type": "application/json"}
NOW = 1_785_000_000_000


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    app = api.create_app(runtime)
    spawn = Mock()
    clock = SimpleNamespace(now=100.0)
    environment = {
        "Path": "synthetic-system-path",
        "TEMP": str(tmp_path),
        "SYSTEMROOT": str(tmp_path / "system"),
        "BINANCE_API_KEY": "synthetic-key",
        "BINANCE_API_SECRET": "synthetic-secret",
        "SMART_MONEY_RUNTIME": str(tmp_path / "unrelated"),
        "PYTHONPATH": str(tmp_path / "injected"),
        "HTTP_PROXY": "http://example.invalid",
        "UNRELATED_FLAG": "synthetic-value",
    }
    subprocess = SimpleNamespace(
        Popen=spawn,
        DEVNULL=api.subprocess.DEVNULL,
        CREATE_NO_WINDOW=getattr(api.subprocess, "CREATE_NO_WINDOW", 0),
    )
    monkeypatch.setattr(api, "subprocess", subprocess)
    monkeypatch.setattr(api, "os", SimpleNamespace(environ=environment))
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: clock.now))

    # Avoid TestClient's context manager so no terminal services are initialized.
    client = TestClient(app, base_url=LOCAL_URL, client=("127.0.0.1", 1234))
    try:
        yield app, client, spawn, clock
    finally:
        client.close()
        assert not runtime.exists()


def test_workspace_launch_passes_only_fixed_command_and_allowlisted_environment(workspace):
    _, client, spawn, _ = workspace
    response = client.post(WORKSPACE, headers=HEADERS, content=b"{}")

    assert response.status_code == 200
    assert response.json()["ok"] is True
    interpreter = getattr(api.sys, "_base_executable", api.sys.executable)
    spawn.assert_called_once_with(
        [interpreter, "-X", "utf8", "-E", "-s", "-B", "-m", "scripts.spot_demo_ui"],
        cwd=api.ROOT,
        stdin=api.subprocess.DEVNULL,
        stdout=api.subprocess.DEVNULL,
        stderr=api.subprocess.DEVNULL,
        creationflags=api.subprocess.CREATE_NO_WINDOW,
        env={name: api.os.environ[name] for name in ("Path", "TEMP", "SYSTEMROOT")},
    )


@pytest.mark.parametrize(
    ("url", "header_overrides", "body", "status"),
    [
        (WORKSPACE, {"origin": None}, b"{}", 403),
        (WORKSPACE, {"origin": "http://localhost:40600"}, b"{}", 403),
        (WORKSPACE, {"sec-fetch-site": "cross-site"}, b"{}", 403),
        (WORKSPACE, {"host": "example.invalid"}, b"{}", 403),
        (WORKSPACE, {"content-type": "text/plain"}, b"{}", 403),
        (WORKSPACE, {}, b"", 400),
        (WORKSPACE, {}, b"[]", 400),
        (WORKSPACE, {}, b'{"key":"synthetic-key"}', 400),
        (WORKSPACE, {}, b'{"mode":"live"}', 400),
        (WORKSPACE + "?mode=live", {}, b"{}", 400),
    ],
)
def test_workspace_rejects_nonlocal_or_parameterized_requests(
    workspace, url, header_overrides, body, status
):
    _, client, spawn, _ = workspace
    headers = {key: val for key, val in (HEADERS | header_overrides).items() if val is not None}
    response = client.post(url, headers=headers, content=body)

    assert response.status_code == status
    assert "synthetic-key" not in response.text
    spawn.assert_not_called()


def test_workspace_rejects_remote_peer_with_local_host_and_origin(workspace):
    app, _, spawn, _ = workspace
    client = TestClient(app, base_url=LOCAL_URL, client=("192.0.2.1", 1234))
    try:
        response = client.post(WORKSPACE, headers=HEADERS, content=b"{}")
    finally:
        client.close()

    assert response.status_code == 403
    spawn.assert_not_called()


def test_workspace_enforces_isolated_instance(workspace):
    app, client, spawn, _ = workspace
    app.state.instance_id = "synthetic-instance"
    app.state.isolated_instance = True

    assert client.post(WORKSPACE, headers=HEADERS, content=b"{}").status_code == 409
    wrong = HEADERS | {"x-smart-money-instance": "other-instance"}
    assert client.post(WORKSPACE, headers=wrong, content=b"{}").status_code == 409
    spawn.assert_not_called()

    expected = HEADERS | {"x-smart-money-instance": app.state.instance_id}
    assert client.post(WORKSPACE, headers=expected, content=b"{}").status_code == 200
    spawn.assert_called_once()


def test_workspace_throttles_successful_launches_for_two_seconds(workspace):
    _, client, spawn, clock = workspace

    assert client.post(WORKSPACE, headers=HEADERS, content=b"{}").status_code == 200
    clock.now += 1.99
    assert client.post(WORKSPACE, headers=HEADERS, content=b"{}").status_code == 429
    spawn.assert_called_once()

    clock.now = 102.0
    assert client.post(WORKSPACE, headers=HEADERS, content=b"{}").status_code == 200
    assert spawn.call_count == 2


def test_workspace_hides_os_error_details_and_allows_retry(workspace):
    _, client, spawn, _ = workspace
    spawn.side_effect = [OSError("synthetic-private-path"), None]

    failed = client.post(WORKSPACE, headers=HEADERS, content=b"{}")

    assert failed.status_code == 503
    assert "币安实时模拟.cmd" in failed.json()["error"]
    assert "synthetic-private-path" not in failed.text
    assert client.post(WORKSPACE, headers=HEADERS, content=b"{}").status_code == 200
    assert spawn.call_count == 2


def test_paper_marks_track_peak_gap_and_stale_valuation_without_rewriting_history():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE marks(owner TEXT, minute INTEGER, ts INTEGER, nav REAL)")
        db.executemany(
            "INSERT INTO marks VALUES(?, ?, ?, ?)",
            [
                ("paper.ai", 4, 240_000, 10_200),
                ("paper.ai", 1, 60_000, 9_500),
                ("paper.ai", 2, 120_000, 12_000),
                ("paper.half", 3, 180_000, 30_000),
                ("paper.ai", 7, 420_000, 9_000),
            ],
        )
        marks = PaperMarks("paper.ai")

        assert marks.update(db, 59_999, None) == {
            "equity": [],
            "drawdown": None,
            "gaps": 0,
            "valued_at": None,
        }
        first = marks.update(db, 240_000, 1.0)
        assert first == {
            "equity": [(60_000, 9_500), (120_000, 12_000), (240_000, 10_200)],
            "drawdown": pytest.approx(0.15),
            "gaps": 1,
            "valued_at": 240_000,
        }
        assert marks.update(db, 419_999, None) == (first | {"valued_at": None})
        assert marks.update(db, 420_000, None) == {
            "equity": first["equity"] + [(420_000, 9_000)],
            "drawdown": pytest.approx(0.25),
            "gaps": 2,
            "valued_at": None,
        }


def quote_percent(rest_extra, stream_extra):
    rest = {
        "symbol": "BTCUSDT",
        "bidPrice": "100",
        "askPrice": "101",
        "bidQty": "2",
        "askQty": "2",
        "lastPrice": "100",
        "quoteVolume": "300",
        "closeTime": NOW,
    }
    stream = {
        "e": "24hrTicker",
        "s": "BTCUSDT",
        "b": "100",
        "a": "101",
        "B": "2",
        "A": "2",
        "c": "100",
        "q": "300",
        "C": NOW,
        "E": NOW,
    }
    from_rest = parse_tickers(rest | rest_extra, ["BTCUSDT"], NOW)["BTCUSDT"]
    assert parse_stream(stream | stream_extra, "BTCUSDT", NOW) == from_rest
    return from_rest


@pytest.mark.parametrize(("value", "expected"), [("-100", -100.0), ("0", 0.0), ("2.25", 2.25)])
def test_rolling_percent_is_in_percentage_points(value, expected):
    assert quote_percent({"priceChangePercent": value}, {"P": value})["change_pct"] == expected


@pytest.mark.parametrize("value", [None, True, 0, "NaN", "1e2", "-100.01", "9" * 13])
def test_invalid_rolling_percent_leaves_required_quote_intact(value):
    baseline = quote_percent({}, {})
    assert "change_pct" not in baseline
    assert quote_percent({"priceChangePercent": value}, {"P": value}) == baseline
