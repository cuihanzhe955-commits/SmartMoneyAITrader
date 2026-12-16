"""Standalone read/restore and write-once storage for offline training versions.

No PyTorch or project imports so a verified copy on a second disk can restore a lost
checkout. Work on trusted local disks. A digest detects damage, not a malicious owner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

TAG = b"smartmoney-research-vault/v1\n"
HEX = re.compile("[0-9a-f]{64}")
FAMILY = re.compile("[a-z0-9][a-z0-9_-]{0,70}")
EXTENSIONS = {".json", ".jsonl", ".npz", ".npy", ".md", ".py", ".txt", ".zip", ".checksum", ".csv", ".sha256"}
BLOCKED = {
    "runtime",
    "secrets",
    "private",
    "wallet",
    "credentials",
    "tests.zip",
    "cookies",
    "node_modules",
    "logs",
    "env",
    "accounts",
    "account",
    "secrets.json",
    "credentials.json",
    "__pycache__",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_id(value):
    require(isinstance(value, str) and HEX.fullmatch(value), "expected a full SHA-256 address")
    return value


def relative(name):
    require(
        isinstance(name, str) and name and len(name) < 600 and "\\" not in name and ":" not in name,
        "unsafe filename",
    )
    pieces = name.split("/")
    for word in pieces:
        require(
            word
            and not word.startswith(".")
            and word == word.strip()
            and not word.endswith(".")
            and word.casefold() not in BLOCKED
            and not PureWindowsPath(word).is_reserved()
            and not re.search(r'[\x00-\x1f<>:"|?*]', word),
            "unsafe archive component",
        )
    require(Path(name).suffix.lower() in EXTENSIONS, "file type excluded")
    return name


def safe_path(path):
    """Reject reparse points, including directories above the managed root."""
    path = Path(path)
    require(".." not in path.parts, "parent traversal")
    path = path.absolute()
    for part in (path, *path.parents):
        try:
            s = part.lstat()
        except FileNotFoundError:
            continue
        require(
            not stat.S_ISLNK(s.st_mode)
            and not getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            "symbolic link or junction",
        )
    return path


def valid_names(names):
    seen = set()
    for key in names:
        val = relative(key).casefold()
        require(val not in seen, "path collision")
        seen.add(val)
    for name in seen:
        parts = name.split("/")
        require(
            not any("/".join(parts[:i]) in seen for i in range(1, len(parts))), "file/directory collision"
        )


def sync_folder(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish_file(path, *, data=None, source=None, expected=None):
    """Only link a fully closed, flushed file. Never replace a different existing object."""
    path = safe_path(path)
    require((data is None) != (source is None), "one payload required")
    h = sha(data) if data is not None else checked_id(expected)
    if expected is not None:
        require(expected == h, "unexpected payload identity")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".pending-", dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                if source is not None:
                    with safe_path(source).open("rb") as src:
                        shutil.copyfileobj(src, f, 1024 * 1024)
                else:
                    f.write(data)
                f.flush()
                os.fsync(f.fileno())
            if source is not None:
                require(digest(temp) == h, "source changed during copy")
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
            sync_folder(path.parent)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    require(safe_path(path).is_file() and digest(path) == h, "conflict or corrupted object")
    return path


@contextmanager
def exclusive(path):
    """One writer at a time. The OS releases the lock on process death."""
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if not f.tell():
            f.write(b"1")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def inspect_file(source):
    src = safe_path(source)
    require(src.is_file(), "source is not a file")
    relative(src.name)
    return {"sha256": digest(src), "bytes": src.stat().st_size}


class Vault:
    def __init__(self, path, create=False):
        self.root = safe_path(path)
        marker = self.root / "VAULT-v1"
        if create and not marker.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            require(not any(self.root.iterdir()), "refuse unowned folder")
            publish_file(marker, data=TAG)
        require(safe_path(marker).read_bytes() == TAG, "not a model vault")

    def blob(self, h):
        return self.root / "objects" / checked_id(h)[:2] / h

    def manifest_path(self, version):
        return self.root / "versions" / (checked_id(version) + ".json")

    def inventory(self):
        folder = safe_path(self.root / "versions")
        return [p.stem for p in sorted(folder.glob("*.json")) if HEX.fullmatch(p.stem)]

    def manifest(self, version):
        path = safe_path(self.manifest_path(version))
        body = path.read_bytes()
        require(sha(body) == version, "bad manifest checksum")
        m = json.loads(body)
        require(
            m["schema"] == 1
            and FAMILY.fullmatch(m["family"])
            and isinstance(m["metadata"], dict)
            and isinstance(m["files"], dict)
            and m["files"]
            and m["scope"] == "offline",
            "invalid manifest",
        )
        valid_names(m["files"])
        if m["parent"] is not None:
            checked_id(m["parent"])
            require(m["parent"] != version, "recursive manifest")
        return m

    def _record(self, name, rec):
        obj = safe_path(self.blob(rec["sha256"]))
        require(
            obj.is_file() and obj.stat().st_size == rec["bytes"] and digest(obj) == rec["sha256"],
            "corrupt or incomplete backup: " + name,
        )
        return obj

    def verify(self, version):
        m = self.manifest(version)
        for name, rec in m["files"].items():
            self._record(name, rec)
        return m

    def publish(self, family, files, metadata, parent=None):
        require(FAMILY.fullmatch(family) and files and isinstance(metadata, dict), "invalid release")
        valid_names(files)
        if parent is not None:
            self.manifest(parent)
        meta = json.loads(encode(metadata))
        entries = {}
        for name, src in sorted(files.items()):
            rec = inspect_file(src)
            publish_file(self.blob(rec["sha256"]), source=src, expected=rec["sha256"])
            entries[name] = rec
        data = encode(
            {
                "schema": 1,
                "scope": "offline",
                "family": family,
                "files": entries,
                "metadata": meta,
                "parent": parent,
            }
        )
        version = sha(data)
        publish_file(self.manifest_path(version), data=data)
        return version

    def replicate(self, version, other):
        """Rehash bytes at both ends. Replicate the ancestry before accepting a child."""
        require(
            other.root != self.root
            and not other.root.is_relative_to(self.root)
            and not self.root.is_relative_to(other.root),
            "backup must be separate",
        )
        m = self.manifest(version)
        parent = m["parent"]
        if parent and not other.manifest_path(parent).exists():
            self.replicate(parent, other)
        if parent:
            other.manifest(parent)
        for name, rec in m["files"].items():
            src = self._record(name, rec)
            publish_file(other.blob(rec["sha256"]), source=src, expected=rec["sha256"])
        publish_file(other.manifest_path(version), data=encode(m), expected=version)
        return version

    def restore(self, version, destination):
        return self.restore_many([version], destination)

    def release(self, receipt):
        name = Path(receipt)
        require(re.fullmatch(r"baseline-[0-9a-f]{64}\.json", name.name), "invalid release receipt")
        path = safe_path(self.root / "releases" / name.name)
        raw = path.read_bytes()
        require(sha(raw) == name.stem.split("-")[-1], "damaged release receipt")
        rows = json.loads(raw)
        require(isinstance(rows, dict) and rows, "empty release")
        versions = []
        for tag, rec in rows.items():
            manifest = self.manifest(rec["version"])
            require(
                manifest["family"] == tag and len(manifest["files"]) == rec["files"],
                "release catalog mismatch",
            )
            versions.append(rec["version"])
        return versions

    def restore_many(self, versions, destination):
        dest = safe_path(destination)
        require(not dest.is_relative_to(self.root) and not self.root.is_relative_to(dest), "inside vault")
        if dest.exists():
            raise FileExistsError(dest)
        catalog = {}
        for version in versions:
            m = self.verify(version)
            require(not catalog.keys() & m["files"].keys(), "duplicate archive path")
            catalog.update(m["files"])
        require(catalog, "empty restore")
        valid_names(catalog)
        dest.mkdir(parents=True, exist_ok=False)
        for name, rec in catalog.items():
            target = safe_path(dest / name)
            require(target.is_relative_to(dest), "invalid restore path")
            publish_file(target, source=self.blob(rec["sha256"]), expected=rec["sha256"])
        return dest


def main():
    p = argparse.ArgumentParser(description="只读列出、校验或恢复本机离线训练版本")
    p.add_argument("action", choices=("list", "verify", "restore"))
    p.add_argument("--vault", type=Path, default=Path("artifacts/spot-model-vault-v1"))
    p.add_argument("--version")
    p.add_argument("--release", help="Full baseline receipt filename")
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    v = Vault(args.vault)
    if args.action == "list":
        for vid in v.inventory():
            m = v.manifest(vid)
            print(m["family"], vid, len(m["files"]))
    elif args.action == "verify":
        for vid in [args.version] if args.version else v.inventory():
            m = v.verify(vid)
            print("OK", m["family"], vid, len(m["files"]))
    else:
        require(
            bool(args.version) != bool(args.release) and args.dest,
            "restore requires exactly one version or release, plus destination",
        )
        versions = v.release(args.release) if args.release else [args.version]
        print(v.restore_many(versions, args.dest))


if __name__ == "__main__":
    main()
