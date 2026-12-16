"""The fallback is a new execution of the same trial, not a second pick at the data."""

import json
from pathlib import Path

import pytest

from scripts import spot_model_store as store
from scripts import spot_paced_snapshot as snap


def failure_fixture(tmp_path, message=None):
    directory = tmp_path / "runs" / "abc"
    directory.mkdir(parents=True)
    log = directory / "train.log"
    log.write_text(
        "GPU waiting\nValueError: " + (message or snap.TIMEOUT) + "\n", encoding="utf8"
    )
    start = {
        "phase": "train",
        "controller": 1,
        "worker": 2,
        "execution": "none",
        "network": False,
        "promotion": False,
    }
    record = dict(
        **start, exit_code=1, scratch_removed=True, log_sha256=store.digest(log)
    )
    (directory / "train-start.json").write_bytes(store.encode(start))
    (directory / "train-end.json").write_bytes(store.encode(record))
    return directory


def test_only_cooling_failure_authorizes_restart(tmp_path):
    directory = failure_fixture(tmp_path)
    assert snap.ready(directory, tmp_path)
    (directory / "train.log").write_bytes(b"new bytes")
    with pytest.raises(ValueError, match="digest"):
        snap.ready(directory, tmp_path)


def test_unrelated_worker_failure_is_never_retried(tmp_path):
    directory = failure_fixture(tmp_path, "data integrity")
    with pytest.raises(ValueError, match="thermal"):
        snap.ready(directory, tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("scratch_removed", False),
        ("controller", 99),
        ("exit_code", 0),
        ("network", True),
        ("phase", "score"),
        ("execution", "live"),
        ("promotion", True),
    ],
)
def test_require_matching_and_closed_run(tmp_path, key, value):
    directory = failure_fixture(tmp_path)
    target = directory / "train-end.json"
    record = snap.load(target)
    record[key] = value
    target.write_bytes(store.encode(record))
    with pytest.raises(ValueError):
        snap.ready(directory, tmp_path)


@pytest.mark.parametrize(
    "filename", ["public", "result.json", "sealed.json", "forecasts.npz"]
)
def test_no_repeat_after_model_or_data_access(tmp_path, filename):
    directory = failure_fixture(tmp_path)
    (tmp_path / filename).touch()
    with pytest.raises(ValueError, match="already exists"):
        snap.ready(directory, tmp_path)


def test_conflicting_attempt_and_unfinished_attempt(tmp_path):
    directory = failure_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        snap.ready(tmp_path / "missing", tmp_path)
    other = directory.parent / "other"
    other.mkdir()
    (other / "train-start.json").touch()
    with pytest.raises(ValueError, match="another original"):
        snap.ready(directory, tmp_path)


def test_recipe_only_alters_ownership_and_admission():
    table = snap.files()
    assert table == snap.files()
    assert {path.parent for path in table} == {snap.ROOT}
    parent = snap.base.plan()
    protocol = json.loads(table[snap.ROOT / "protocol.json"])
    capacity = protocol.pop("scheduler")
    assert capacity["original"] == snap.base.LOCK
    assert parent == protocol
    assert capacity["gpu"] == store.digest(snap.SUPPORT[0])
    for name in ("eval", "report", "day", "archives", "supplement"):
        src = table[snap.ROOT / (name + ".py")].decode()
        src = src.replace(snap.ROOT.as_posix(), snap.ORIGINAL.as_posix()).replace(
            "pace16-", "tide16-"
        )
        for module in snap.MODULES:
            src = src.replace(
                f"from {snap.PACKAGE} import {module} as ",
                f"from scripts import spot_tide_{module} as ",
            )
        expected = Path("scripts/spot_tide_" + name + ".py").read_text(encoding="utf8")
        assert src == expected
    fit = table[snap.ROOT / "fit.py"].decode()
    assert "spot_paced_gpu.prepare_cuda()" in fit and "base.training.fit(" in fit
    run = table[snap.ROOT / "run.py"].decode()
    assert "snapshot.ready()" in run and "snapshot.verify()" in run
    assert run.index("snapshot.ready()") < run.index("proc = subprocess.Popen(")
    assert "sys.addaudithook(_offline)" in run
    assert "store.exclusive(snapshot.ORIGINAL" in run
    assert "from artifacts.dec16_paced_v1 import {module} as study" in run
    assert "scratch.environment(temp)" in run


def test_incompatible_upstream_recipe_is_rejected():
    for original in ("a", "bb"):
        with pytest.raises(ValueError):
            snap.once(original, "b", "c")
