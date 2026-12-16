import hashlib
import json

import numpy as np
import pytest

from scripts.spot_model_checkpoint import Checkpoints
from scripts.spot_model_store import Vault


def test_cold_checkpoint_recovery_can_seed_a_replacement_primary(tmp_path):
    primary = Vault(tmp_path / "A", create=True)
    mirror = Vault(tmp_path / "F", create=True)
    identity = {"seed": 7, "data": "a" * 64}
    job = "cold-restore"
    cursor = {"epoch": 2, "batch": 41}
    weights = np.array([[1, -2], [3, -4]], dtype=np.float32)
    moments = np.array([0.125, 0.25], dtype=np.float64)
    original = Checkpoints(primary, mirror, job, identity)
    original.save(41, cursor, {"weights": weights, "optimizer_moments": moments})
    (primary_file,) = original.folder(primary).glob("00000041-*.npz")
    (mirror_file,) = original.folder(mirror).glob("00000041-*.npz")
    assert primary_file.read_bytes() == mirror_file.read_bytes()

    primary.root.rename(tmp_path / "unavailable-primary")
    assert not primary.root.exists()
    replacement = Vault(tmp_path / "A2", create=True)
    recovered = Checkpoints(replacement, Vault(mirror.root), job, identity)
    step, state, arrays = recovered.latest()
    assert step == 41
    assert state == cursor
    np.testing.assert_array_equal(arrays["weights"], weights, strict=True)
    np.testing.assert_array_equal(arrays["optimizer_moments"], moments, strict=True)

    next_cursor = {"epoch": 2, "batch": 42}
    next_arrays = {"weights": weights + 1, "optimizer_moments": moments * 2}
    recovered.save(42, next_cursor, next_arrays)
    empty_peer = Vault(tmp_path / "empty-peer", create=True)
    from_replacement = Checkpoints(Vault(replacement.root), empty_peer, job, identity)
    assert not list(from_replacement.folder(empty_peer).glob("*.npz"))
    step, state, arrays = from_replacement.latest()
    assert step == 42
    assert state == next_cursor
    assert arrays.keys() == next_arrays.keys()
    for name, expected in next_arrays.items():
        np.testing.assert_array_equal(arrays[name], expected, strict=True)


def write_release(vault, catalog):
    data = json.dumps(catalog, sort_keys=True).encode("utf-8")
    filename = f"baseline-{hashlib.sha256(data).hexdigest()}.json"
    release_folder = vault.root / "releases"
    release_folder.mkdir(exist_ok=True)
    (release_folder / filename).write_bytes(data)
    return filename


@pytest.fixture
def release(tmp_path):
    primary = Vault(tmp_path / "A", create=True)
    mirror = Vault(tmp_path / "F", create=True)
    expected = {
        "model/config.json": b'{"lookback":12}\n',
        "model/metrics.json": b'{"rows":2}\n',
        "strategy/rule.py": b"LOOKBACK = 12\n",
    }
    sources = tmp_path / "sources"
    sources.mkdir()
    files = {}
    for path, content in expected.items():
        source = sources / path.rsplit("/", 1)[-1]
        source.write_bytes(content)
        files[path] = source

    model = primary.publish(
        "spot-v1",
        {name: path for name, path in files.items() if name.startswith("model/")},
        {},
    )
    rule = primary.publish(
        "rules-v1", {"strategy/rule.py": files["strategy/rule.py"]}, {}, parent=model
    )
    primary.replicate(rule, mirror)
    receipt = write_release(
        mirror,
        {
            "spot-v1": {"version": model, "files": 2},
            "rules-v1": {"version": rule, "files": 1},
        },
    )
    primary.root.rename(tmp_path / "unavailable-primary")
    sources.rename(tmp_path / "unavailable-sources")
    return Vault(mirror.root), receipt, expected


def test_mirror_restores_all_files_from_content_addressed_release(tmp_path, release):
    mirror, receipt, expected = release
    versions = mirror.release(receipt)
    assert len(versions) == 2
    destination = tmp_path / "restored"
    mirror.restore_many(versions, destination)
    actual = {
        path.relative_to(destination).as_posix(): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    assert actual == expected


def test_release_rejects_a_digest_that_no_longer_matches(release):
    mirror, receipt, _ = release
    path = mirror.root / "releases" / receipt
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="damaged release receipt"):
        mirror.release(receipt)


def test_release_rejects_two_archives_with_the_same_target(tmp_path):
    vault = Vault(tmp_path / "F", create=True)
    source = tmp_path / "source.json"
    source.write_bytes(b"{}")
    first = vault.publish("first-v1", {"model/config.json": source}, {})
    second = vault.publish("second-v1", {"model/config.json": source}, {})
    receipt = write_release(
        vault,
        {
            "first-v1": {"version": first, "files": 1},
            "second-v1": {"version": second, "files": 1},
        },
    )
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="duplicate archive path"):
        vault.restore_many(vault.release(receipt), destination)
    assert not destination.exists()


def test_mirror_restore_rejects_existing_destination(tmp_path, release):
    mirror, receipt, _ = release
    destination = tmp_path / "existing"
    destination.mkdir()
    kept = destination / "keep.json"
    kept.write_bytes(b'{"keep":true}')
    with pytest.raises(FileExistsError):
        mirror.restore_many(mirror.release(receipt), destination)
    assert list(destination.iterdir()) == [kept]
    assert kept.read_bytes() == b'{"keep":true}'
