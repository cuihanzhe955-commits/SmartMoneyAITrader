"""Only synthetic transport and subprocesses: no account or public connection."""

import ssl
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock

import pytest

from scripts import spot_demo_runner as runner
from scripts import spot_demo_wire as wire


@pytest.mark.parametrize(
    ("path", "kind", "label"),
    [
        ("time", ssl.SSLEOFError, "公开取时"),
        ("account", ConnectionError, "模拟账户查询"),
        ("openOrders", TimeoutError, "模拟挂单核对"),
    ],
)
def test_operator_sees_failed_read_stage_but_not_request(path, kind, label, monkeypatch):
    client = wire.DemoTransport()
    transport = Mock()
    transport.request.side_effect = kind("do-not-log-body")
    client._conn = transport
    with pytest.raises(wire.DemoReadInterrupted) as error:
        client._send("GET", wire.PREFIX + path + "?query=do-not-log-query", None, {})
    assert label in str(error.value)
    assert "do-not-log" not in str(error.value)
    if kind is ssl.SSLEOFError:
        assert "TLS" in str(error.value)
    assert client._conn is None
    transport.close.assert_called_once()
    transport.request.assert_called_once()


def test_automatic_daily_model_inherits_only_isolated_scratch(tmp_path, monkeypatch):
    day = date(2025, 11, 6)
    monkeypatch.setenv("DEMO_ACCOUNT_TEST_SENTINEL", "private-placeholder")
    monkeypatch.setenv("PYTHONPATH", "untrusted-placeholder")
    trainer = tmp_path / "env/Scripts/python.exe"
    trainer.parent.mkdir(parents=True)
    trainer.touch()
    monkeypatch.setattr(runner, "GPU", tmp_path)
    monkeypatch.setattr(runner, "utc_day", lambda _: day)
    monkeypatch.setattr(runner, "load_signal", lambda _: ({"source": "sample"}, "hash"))
    temp = tmp_path / "test-scratch"
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.communicate.return_value = (b'{"day":"2025-11-06","key":"hash"}', None)
    proc.poll.return_value = 0
    proc.returncode = 0
    events = []

    @contextmanager
    def folder():
        temp.mkdir()
        yield temp
        events.append("cleanup")
        temp.rmdir()

    def start(args, **kw):
        env = kw["env"]
        assert temp.is_dir() and env["TEMP"] == env["TMP"] == env["TMPDIR"] == str(temp)
        assert all(
            Path(env[k]).parent == temp for k in ("CUDA_CACHE_PATH", "TORCH_HOME", "APPDATA", "LOCALAPPDATA")
        )
        assert "DEMO_ACCOUNT_TEST_SENTINEL" not in env and "PYTHONPATH" not in env
        assert "private-placeholder" not in str(args)
        assert args[-1].index("_worker(False)") < args[-1].index("spot_demo_model")
        events.append("start")
        return proc

    monkeypatch.setattr(runner.spot_train_scratch, "scratch", folder)
    monkeypatch.setattr(runner.subprocess, "Popen", start)
    assert runner.refresh_model(day, {"sha": "sample", "end": str(day)}, Event())[1] == "hash"
    assert events == ["start", "cleanup"] and not temp.exists()


def test_no_suitable_volume_blocks_training_instead_of_spilling(tmp_path, monkeypatch):
    trainer = tmp_path / "env/Scripts/python.exe"
    trainer.parent.mkdir(parents=True)
    trainer.touch()
    monkeypatch.setattr(runner, "GPU", tmp_path)
    monkeypatch.setattr(runner.spot_train_scratch, "volumes", lambda: ([], "system"))
    popen = Mock()
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    with pytest.raises(RuntimeError, match="非系统"):
        runner.refresh_model(date(2025, 11, 6), {}, Event())
    popen.assert_not_called()
