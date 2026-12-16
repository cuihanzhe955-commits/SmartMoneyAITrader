"""Black-box audit tests for canonical feedback and reference-cpu lane behavior."""
from types import SimpleNamespace

import pytest

from scripts import (
    weekly_learning_evaluation as ev,
    weekly_learning_feedback as fb,
    weekly_learning_stream as stream,
)


def _setup_audit(tmp_path, monkeypatch, latest):
    """Stub evaluation, shadow, and feedback lookups inside tmp_path."""
    fb_dir, calls = tmp_path / "feedback", []
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(fb, "FOLDER", fb_dir)
    monkeypatch.setattr(ev, "development", lambda: SimpleNamespace(end="panel"))
    monkeypatch.setattr(
        ev, "verify", lambda root, cancelled=None, panel=None: {"versions": 1, "checked": True, "last": latest}
    )
    monkeypatch.setattr(
        ev, "evaluate", lambda root, cancelled=None, panel=None: {"sha256": "0" * 64, "screen": False, "released": False}
    )
    monkeypatch.setattr(
        ev, "Journal", lambda root, lock: SimpleNamespace(root=root, versions={latest: {}}, latest=latest)
    )
    monkeypatch.setattr(
        stream, "verify_shadow", lambda panel, primary, cancelled=None: (panel, SimpleNamespace(versions={"s1": {}}), 2)
    )
    monkeypatch.setattr(fb, "rules", lambda: {"dev_final": "canon"})

    def fake_run(panel, primary, shadow, *, folder=None, cancelled=None, readonly=False):
        calls.append(readonly)
        if not readonly:
            raise AssertionError("audit must pass readonly=True")
        target = fb_dir if folder is None else folder
        if not (target / "historical.json").is_file() or not any((target / "issued").glob("*.json")):
            raise ValueError("Missing forecast evidence")
        return {"issued": 3}

    monkeypatch.setattr(fb, "run", fake_run)
    return fb_dir, calls


def test_canonical_audit_fails_closed_when_historical_missing(tmp_path, monkeypatch):
    """Canonical ROOT/versions study at dev_final must fail closed if historical.json is absent."""
    fb_dir, _ = _setup_audit(tmp_path, monkeypatch, "canon")
    with pytest.raises((ValueError, FileNotFoundError)):
        ev.audit(tmp_path / "versions")
    assert not (fb_dir / "historical.json").exists()


def test_canonical_audit_reads_existing_summary_readonly(tmp_path, monkeypatch):
    """Canonical study with historical.json and issued data must propagate readonly=True."""
    fb_dir, calls = _setup_audit(tmp_path, monkeypatch, "canon")
    (fb_dir / "issued").mkdir(parents=True)
    (fb_dir / "historical.json").write_bytes(b'{"rule":"ok"}')
    (fb_dir / "issued" / "2025-03-02.json").write_bytes(b"{}")
    out = ev.audit(tmp_path / "versions")
    assert calls == [True]
    assert out["feedback"] == 3
    assert out["shadow"] == 1 and out["shadow_settled"] == 2
    assert (fb_dir / "historical.json").read_bytes() == b'{"rule":"ok"}'


def test_canonical_audit_rejects_missing_issued_data(tmp_path, monkeypatch):
    """Canonical study with historical.json must still reject missing issued records."""
    fb_dir, calls = _setup_audit(tmp_path, monkeypatch, "canon")
    fb_dir.mkdir(parents=True)
    (fb_dir / "historical.json").write_bytes(b'{"rule":"ok"}')
    with pytest.raises(ValueError, match="Missing forecast evidence"):
        ev.audit(tmp_path / "versions")
    assert calls == [True]
    assert not (fb_dir / "issued").exists()


def test_reference_cpu_lane_skips_feedback(tmp_path, monkeypatch):
    """Reference-cpu studies never require or invoke feedback."""
    _, calls = _setup_audit(tmp_path, monkeypatch, "reference-cpu")
    in_versions = ev.audit(tmp_path / "versions")
    assert "feedback" not in in_versions
    assert in_versions["shadow"] == 1 and in_versions["shadow_settled"] == 2
    isolated = ev.audit(tmp_path / "reference-cpu")
    assert "feedback" not in isolated and "shadow" not in isolated
    assert calls == []
