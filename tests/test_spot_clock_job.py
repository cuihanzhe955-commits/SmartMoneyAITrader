"""Offline settlement and handoff behavior. No workers, downloads, or accounts."""

import json

import numpy as np
import pytest

from scripts import spot_clock_job as job
from scripts import spot_clock_report as report
from scripts import spot_clock_router as router
from scripts import spot_paced_snapshot as snapshot


def test_missing_terminal_record_never_authorizes_launch(tmp_path):
    seconds = [0.0]

    def sleep(delay):
        seconds[0] += delay

    with pytest.raises(TimeoutError):
        job.wait_file(tmp_path / "missing", 7, clock=lambda: seconds[0], sleep=sleep)
    assert seconds[0] == 7


def test_success_does_not_repeat_training(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "PRIOR_RUN", tmp_path)
    monkeypatch.setattr(snapshot, "ready", lambda: pytest.fail("duplicate attempt"))
    for phase in (
        "train",
        "fetch-history",
        "score",
        "verify",
        "fetch-day",
        "verify-day",
    ):
        (tmp_path / (phase + "-end.json")).write_text(json.dumps({"exit_code": 0}))
    assert job.first_status() == ("original", 0)
    (tmp_path / "score-end.json").write_text(json.dumps({"exit_code": 7}))
    assert job.first_status() == ("original", 7)


def test_reject_unverified_failure(monkeypatch):
    monkeypatch.setattr(job, "wait_file", lambda *a: {"exit_code": 1})

    def reject():
        raise ValueError("checksum failure")

    monkeypatch.setattr(snapshot, "ready", reject)
    with pytest.raises(ValueError, match="checksum"):
        job.first_status()


def test_approved_retry_only_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(job, "wait_file", lambda *a: {"exit_code": 1})
    monkeypatch.setattr(job, "ORIGINAL", tmp_path)
    monkeypatch.setattr(snapshot, "ready", lambda: True)
    monkeypatch.setattr(snapshot, "verify", lambda: True)

    def mockrun():
        calls.append("single")
        return 9

    monkeypatch.setattr(job, "_retry", mockrun)
    assert job.first_status() == ("paced", 9)
    assert calls == ["single"]


def test_aligned_removes_same_calendar_week():
    old = {"weekly": {"A": 10.0, "B": 2.0, "C": -1.0}}
    new = {
        "weekly": {"A": 2.0, "B": 11.0, "C": -1.0},
        "best_week": "B",
        "without_best_week": 1.0,
    }
    assert router.aligned(new, old) == {
        "week": "B",
        "candidate": 1.0,
        "peer": 9.0,
        "gain": -8.0,
    }
    assert router.aligned({"weekly": {"A": 1}, "best_week": "A"}, old) is None
    assert router.aligned({"weekly": {}, "best_week": None}, old) is None
    with pytest.raises(ValueError, match="best week"):
        router.aligned({**new, "without_best_week": 2}, old)


def test_router_fees_and_without_best_week_have_no_replacement():
    stamps = np.array([1767225600000, 1767225600000 + 7 * 86400000], dtype=np.int64)
    paths = np.ones((2, 721, 8))
    paths[0, 300, 0] = 0.9
    paths[:, -1, 0] = [1.05, 0.99]
    flags = np.zeros((2, 8), bool)
    flags[:, 0] = True
    base, bt = router.accounting(stamps, paths, flags, "base")
    stress, st = router.accounting(stamps, paths, flags, "stress")
    assert base["tickets"] == stress["tickets"] == 2
    assert base["net"] > stress["net"]
    assert base["without_best_week"] == pytest.approx(bt[1]["net"])
    assert base["without_best_week"] < 0
    assert base["drawdown_pct"] > 0.60
    assert bt[0]["units"] == st[0]["units"]
    assert base["gross"] - base["fee"] - base["slip"] == pytest.approx(base["net"])
    with pytest.raises(ValueError, match="overlap"):
        router.accounting(np.array([0, 4 * 3600000]), paths, flags, "base")


def test_cost_rows_are_exclusive(monkeypatch):
    def masks(*args):
        return (
            None,
            np.array([-2, -1, 2, 3, 4, 5.0, 5.0, 5.0]),
            np.array([-3, -2, -1, 2, 3, 4.0, 4.0, 4.0]),
            None,
            np.array([True, True, True, False, True, False, False, False]),
        )

    monkeypatch.setattr(router.anchor, "select", masks)
    view = {
        "anchor_pred": np.array([-1, 10, 60, 70, 80, 90, 90, 90]),
        "eligible": np.array([True] * 5 + [False] * 3),
        "swing_truth": np.full(8, 55.0),
    }
    breakdown = router.veto_analysis(view, np.array([0]), np.zeros(1))
    assert [x["n"] for x in breakdown.values()] == [1] * 5
    assert [x["positive"] for x in breakdown.values()] == [1] * 5


def test_insufficient_weeks_render_as_unknown():
    assert report.fmt(None) == "样本不足"
    assert report.fmt(-0.1) == "-0.10000"
