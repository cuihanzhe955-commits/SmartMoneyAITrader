from pathlib import Path

import pytest

from scripts.spot_train_scratch import Volume, _offline, environment, paths, select


def allocate(root):
    return root / "training-scratch"


def test_offline_training_permits_local_hostname_but_no_connection():
    _offline("socket.gethostname", ())
    for event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        with pytest.raises(RuntimeError):
            _offline(event, ())


def test_process_environment_is_isolated(monkeypatch):
    import os

    monkeypatch.setenv("TEMP", "system-temp")
    monkeypatch.setenv("TRAIN_DUMMY_SECRET", "dummy")
    child = environment(Path("data-volume/job"))
    assert child["TEMP"] == str(Path("data-volume/job"))
    assert os.environ["TEMP"] == "system-temp"
    assert "TRAIN_DUMMY_SECRET" not in child
    with pytest.raises(RuntimeError):
        select([Volume(Path("first"), 999, "unknown")], "", allocate)


def test_selection_uses_current_free_space_on_each_run():
    first = Path("first-data-volume")
    second = Path("second-data-volume")

    initial = [Volume(first, 20, "data-1"), Volume(second, 50, "data-2")]
    updated = [Volume(first, 25, "data-1"), Volume(second, 5, "data-2")]

    assert select(initial, "system", allocate) == allocate(second)
    assert select(updated, "system", allocate) == allocate(first)


def test_system_aliases_and_unidentified_or_full_volumes_are_never_allocated():
    data = Path("data-volume")
    attempts = []

    def record(root):
        attempts.append(root)
        return allocate(root)

    candidates = [
        Volume(Path("system-drive"), 900, "System-ID"),
        Volume(Path("system-mount-alias"), 1000, "sYsTeM-iD"),
        Volume(Path("unknown-volume"), 800, ""),
        Volume(Path("full-volume"), 0, "full-id"),
        Volume(Path("unavailable-volume"), -1, "unavailable-id"),
        Volume(data, 10, "data-id"),
    ]
    assert select(candidates, "SYSTEM-ID", record) == allocate(data)
    assert attempts == [data]


def test_unwritable_volume_falls_back_to_next_largest():
    largest = Path("unwritable-volume")
    second = Path("second-largest-volume")
    smallest = Path("smallest-volume")
    attempts = []

    def allocate_if_writable(root):
        attempts.append(root)
        if root == largest:
            raise PermissionError("synthetic allocation failure")
        return allocate(root)

    candidates = [Volume(smallest, 10, "s"), Volume(second, 100, "m"), Volume(largest, 200, "l")]
    assert select(candidates, "system", allocate_if_writable) == allocate(second)
    assert attempts == [largest, second]


def test_no_writable_non_system_volume_raises():
    system = Path("system-volume")
    data = Path("data-volume")
    attempts = []

    def allocate_if_writable(root):
        attempts.append(root)
        if root == data:
            raise OSError("synthetic allocation failure")
        return allocate(root)

    with pytest.raises(RuntimeError):
        select([Volume(system, 100, "system"), Volume(data, 50, "data")], "system", allocate_if_writable)
    assert attempts == [data]


def test_environment_points_temp_and_cache_paths_at_scratch():
    root = Path("data-volume") / "training-scratch"
    env = paths(root)
    for name in ("TEMP", "TMP", "TMPDIR"):
        assert env[name] == str(root)

    for name in (
        "CUDA_CACHE_PATH",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "JOBLIB_TEMP_FOLDER",
    ):
        assert isinstance(env[name], str)
        relative = Path(env[name]).relative_to(root)
        assert relative.parts and ".." not in relative.parts
