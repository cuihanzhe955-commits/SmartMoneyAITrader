"""Offline proof and rendering boundaries for the sidecar comparison."""

import json
from pathlib import Path

import pytest

from scripts import (
    spot_shadow_data as ds,
    spot_shadow_report as ui,
    spot_shadow_score as scoring,
)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    monkeypatch.setattr(ds, "plan", lambda: {"future_from": 300})
    registry = dict(at=100, sources={})
    for name in ("data", "train", "score", "watch", "ledger"):
        script = Path(ui.__file__).with_name(f"spot_shadow_{name}.py")
        registry["sources"][name] = ds.digest(script)
    for name, k in (
        ("plan.json", "protocol"),
        ("secondary.json", "reaction"),
        ("reviewed/model.json", "model"),
    ):
        f = tmp_path / name
        f.parent.mkdir(exist_ok=True)
        registry[k] = ds.save(f, {"name": name})
    ds.save(tmp_path / "evaluation-locked.json", registry)
    return dict(
        type="paper-only",
        eligibility="DO_NOT_PROMOTE",
        primary=registry["protocol"],
        secondary=registry["reaction"],
        model_lock=registry["model"],
        audit={"head": "f" * 64, "rechecked": True, "end": {"reason": "elapsed"}},
    )


def test_report_requires_complete_and_frozen_sources(registered, tmp_path):
    assert ui.verified_inputs(registered, finished=False) == {"future_from": 300}
    manifest = tmp_path / "evaluation-locked.json"
    registry = ui.load(manifest)
    registry["sources"].pop("watch")
    manifest.write_bytes(ds.encode(registry))
    with pytest.raises(ValueError, match="incomplete experiment"):
        ui.verified_inputs(registered, finished=False)


def test_report_rejects_late_lock_or_marking_as_live(registered, tmp_path):
    with pytest.raises(ValueError, match="paper report"):
        ui.verified_inputs(dict(registered, type="live"), finished=False)
    manifest = tmp_path / "evaluation-locked.json"
    manifest.write_bytes(ds.encode(dict(ui.load(manifest), at=300)))
    with pytest.raises(ValueError, match="unregistered experiment"):
        ui.verified_inputs(registered, finished=False)


@pytest.mark.parametrize("name", ["plan.json", "secondary.json", "reviewed/model.json"])
def test_report_detects_metadata_replaced_after_scoring(name, registered, tmp_path):
    (tmp_path / name).write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed study input"):
        ui.verified_inputs(registered, finished=False)


def test_publication_rechecks_observer_receipt_and_scores(
    registered, tmp_path, monkeypatch
):
    log = tmp_path / "logs" / "watch.log"
    log.parent.mkdir()
    log.write_text("wrong hash\n", encoding="utf8")
    with pytest.raises(ValueError, match="missing observer receipt"):
        ui.verified_inputs(registered, finished=True)
    log.write_text("elapsed " + registered["audit"]["head"] + "\n", encoding="utf8")
    monkeypatch.setattr(scoring, "score", lambda: registered)
    assert ui.verified_inputs(registered, finished=True) == {"future_from": 300}
    with pytest.raises(ValueError, match="sealed observations"):
        ui.verified_inputs(dict(registered, profit=999), finished=True)


def test_snapshot_json_cannot_break_out_of_script():
    payload = {"text": "</script><script>alert(1)</script> & 其他", "count": 0}
    html = ui.render(payload)
    assert html.count("</script>") == 1 and "__SNAPSHOT__" not in html
    assert "connect-src 'none'" in html and "form-action 'none'" in html
    src = html.split("const d=", 1)[1].split(";\n", 1)[0]
    assert "<" not in src and json.loads(src) == payload


def test_evidence_filter_rejects_substitutions_and_unneeded_data(tmp_path, monkeypatch):
    folder = tmp_path / "tail" / "timing"
    folder.mkdir(parents=True)
    path = folder / "score.json"
    sample = {key: {} for key in ("monthly", "pooled", "assets", "gate", "intervals")}
    digest = ds.save(path, dict(sample, private_traces="not for display"))
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    monkeypatch.setattr(ui, "RISK_DIGESTS", {"timing": digest})
    assert ui.risk_evidence() == {"timing": sample}
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="unverified risk evidence"):
        ui.risk_evidence()


@pytest.mark.parametrize(
    "name",
    [
        "../result.json",
        "my-result.json",
        "checkpoint-22.json/..",
        "checkpoint-live.json",
    ],
)
def test_publication_never_opens_arbitrary_paths(name):
    with pytest.raises(ValueError, match="local study"):
        ui.publish(name)


def test_published_report_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    ds.save(tmp_path / "result.json", {})
    monkeypatch.setattr(ui, "build", lambda body, finished: {"complete": finished})
    path, digest = ui.publish("result.json")
    assert path.parent == tmp_path and ds.digest(path) == digest
    with pytest.raises(FileExistsError):
        ui.publish("result.json")
    assert ds.digest(path) == digest


@pytest.mark.parametrize(
    "key",
    ["complete", "individual_times_proven", "strict_replay", "asof_inferred", "digest"],
)
def test_supplement_cannot_mask_a_failed_trial(registered, tmp_path, monkeypatch, key):
    from scripts import spot_shadow_reconcile as extra

    data = dict(registered, complete=False, supplement=extra.LOCK)
    data["audit"].update(
        strict_replay=False, individual_times_proven=False, asof_inferred=True
    )
    log = tmp_path / "logs" / "watch.log"
    log.parent.mkdir()
    log.write_text(
        "desk_unconfirmed " + registered["audit"]["head"] + "\n", encoding="utf8"
    )
    monkeypatch.setattr(extra, "score", lambda: data)
    monkeypatch.setattr(ui, "CLOSED_DIGEST", ds.save(tmp_path / "study", data))
    assert ui.verified_inputs(data, finished=True) == {"future_from": 300}
    if key == "complete":
        data[key] = True
    elif key == "digest":
        data["fabricated"] = 1
    else:
        data["audit"][key] = not data["audit"][key]
    with pytest.raises(ValueError, match="diagnostic result"):
        ui.verified_inputs(data, finished=True)


def test_never_pass_off_supplement_as_original(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    for name, body in (
        ("supplement-closed.json", {}),
        ("result.json", {"supplement": "stub"}),
    ):
        ds.save(tmp_path / name, body)
        with pytest.raises(ValueError, match="publication channel"):
            ui.publish(name)
    assert not list(tmp_path.glob("*.html"))
