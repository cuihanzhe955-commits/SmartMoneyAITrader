import hashlib
import re

import pytest

from scripts.spot_model_store import Vault

REJECTED = (ValueError, OSError)


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "source.json"
    source.write_bytes(b'{"version":1}\n')
    return source


def test_publish_is_content_addressed_across_stores_and_retains_parent(tmp_path, source):
    first = Vault(tmp_path / "first", create=True)
    second = Vault(tmp_path / "second", create=True)
    replica = tmp_path / "replica.json"
    replica.write_bytes(source.read_bytes())
    files = {"model/config.json": source}
    metadata = {"inputs": 2, "name": "demo"}

    version = first.publish("demo-v1", files, metadata)
    assert re.fullmatch(r"[0-9a-f]{64}", version)
    assert first.publish("demo-v1", files, metadata) == version
    assert second.publish("demo-v1", {"model/config.json": replica}, {"name": "demo", "inputs": 2}) == version

    reopened = Vault(tmp_path / "first")
    manifest = reopened.verify(version)
    payload = replica.read_bytes()
    assert manifest["family"] == "demo-v1"
    assert manifest["parent"] is None
    assert manifest["metadata"] == metadata
    assert manifest["files"]["model/config.json"] == {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }

    source.write_bytes(b'{"version":2}\n')
    updated = reopened.publish("demo-v1", files, metadata, parent=version)
    assert updated != version
    assert reopened.verify(updated)["parent"] == version
    assert reopened.verify(version) == manifest

    old = tmp_path / "old"
    new = tmp_path / "new"
    reopened.restore(version, old)
    reopened.restore(updated, new)
    assert (old / "model/config.json").read_bytes() == payload
    assert (new / "model/config.json").read_bytes() == source.read_bytes()
    assert second.verify(version) == manifest


def test_corrupt_blob_prevents_verify_and_restore(tmp_path, source):
    vault = Vault(tmp_path / "vault", create=True)
    version = vault.publish("demo-v1", {"config.json": source}, {})
    digest = vault.verify(version)["files"]["config.json"]["sha256"]
    vault.blob(digest).write_bytes(b'{"version":9}\n')

    with pytest.raises(REJECTED):
        vault.verify(version)
    with pytest.raises(REJECTED):
        vault.restore(version, tmp_path / "restored")


@pytest.mark.parametrize(
    "relpath",
    [
        "../config.json",
        "nested/../config.json",
        "/config.json",
        "C:/config.json",
        r"nested\config.json",
        "NUL.json",
        "nested/COM1/config.json",
        "data.sqlite",
        ".env",
        "tests.zip",
    ],
)
def test_publish_rejects_unsafe_paths(tmp_path, source, relpath):
    vault = Vault(tmp_path / "vault", create=True)
    with pytest.raises(REJECTED):
        vault.publish("demo-v1", {relpath: source}, {})


def test_publish_rejects_case_insensitive_collisions(tmp_path, source):
    vault = Vault(tmp_path / "vault", create=True)
    with pytest.raises(REJECTED):
        vault.publish("demo-v1", {"model/Config.json": source, "model/config.json": source}, {})


def test_refuses_nonempty_unowned_store_and_existing_restore_destination(tmp_path, source):
    existing = tmp_path / "existing"
    existing.mkdir()
    existing_file = existing / "config.json"
    existing_file.write_bytes(b"keep these bytes")
    with pytest.raises(REJECTED):
        Vault(existing, create=True)

    vault = Vault(tmp_path / "vault", create=True)
    version = vault.publish("demo-v1", {"config.json": source}, {})
    with pytest.raises(REJECTED):
        vault.restore(version, existing)
    assert list(existing.iterdir()) == [existing_file]
    assert existing_file.read_bytes() == b"keep these bytes"


def test_rejects_malformed_ids_and_unknown_parents(tmp_path, source):
    vault = Vault(tmp_path / "vault", create=True)
    with pytest.raises(REJECTED):
        vault.verify("../invalid")
    with pytest.raises(REJECTED):
        vault.restore("a" * 63, tmp_path / "restored")
    with pytest.raises(REJECTED):
        vault.blob("z" * 64)
    with pytest.raises(REJECTED):
        vault.publish("demo-v1", {"config.json": source}, {}, parent="a" * 64)
