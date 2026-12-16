"""Append-only dual-disk training checkpoints, numeric tensors only.

Incomplete tmp files are never candidates. Different job identities cannot
silently borrow an optimizer. Only the runner is permitted to start training.
"""

from __future__ import annotations

import io
import json
import re
import uuid
import zipfile
from contextlib import contextmanager

import numpy as np

from scripts import spot_model_store as store

require = store.require
FILENAME = re.compile(r"(\d{8})-([0-9a-f]{64})\.npz")
FIELD = re.compile(r"[A-Za-z][a-zA-Z0-9_.]{0,90}")
MAX_BYTES = 64 * 1024 * 1024


def numeric(arrays):
    require(isinstance(arrays, dict) and arrays and len(arrays) < 512, "empty or oversized state")
    for field, value in arrays.items():
        require(
            FIELD.fullmatch(field)
            and field not in ("file", "allow_pickle", "header")
            and isinstance(value, np.ndarray)
            and value.dtype.kind in "biuf"
            and np.isfinite(value).all(),
            "unsafe tensor",
        )
    require(sum(v.nbytes for v in arrays.values()) < MAX_BYTES - 1024 * 1024, "checkpoint too large")


def decode(raw, identity, step):
    require(len(raw) <= MAX_BYTES, "oversized checkpoint")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        files = archive.infolist()
        require(
            1 < len(files) <= 512
            and all(z.compress_type == zipfile.ZIP_STORED for z in files)
            and sum(z.file_size for z in files) <= MAX_BYTES
            and len(set(archive.namelist())) == len(files),
            "invalid tensor archive",
        )
    with np.load(io.BytesIO(raw), allow_pickle=False) as obj:
        header = obj["header"]
        require(header.dtype == np.uint8 and header.ndim == 1 and header.size <= 262144, "invalid header")
        meta = json.loads(header.tobytes())
        require(
            meta["schema"] == 1
            and meta["step"] == step
            and meta["id"] == identity
            and isinstance(meta["state"], dict),
            "snapshot identity mismatch",
        )
        arrays = {k: obj[k] for k in obj.files if k != "header"}
    numeric(arrays)
    return step, meta["state"], arrays


class Checkpoints:
    def __init__(self, left, right, job, identity):
        require(store.FAMILY.fullmatch(job) and isinstance(identity, dict) and identity, "unsafe run id")
        store.relative(job + "/identity.json")
        require(
            not left.root.is_relative_to(right.root) and not right.root.is_relative_to(left.root),
            "two different storage roots required",
        )
        self.job = job
        self.left = left
        self.right = right
        self.binding = store.encode({"job": job, "identity": identity, "schema": 1})
        self.signature = store.sha(self.binding)
        self.recovery = None
        for vault in (left, right):
            p = self.folder(vault) / "identity.json"
            if p.exists():
                require(
                    store.digest(store.safe_path(p)) == self.signature, "other model, dataset or protocol"
                )
            else:
                require(not any(p.parent.glob("*.npz")), "missing checkpoint identity")
        for vault in (left, right):
            store.publish_file(self.folder(vault) / "identity.json", data=self.binding)

    def folder(self, vault):
        return store.safe_path(vault.root / "checkpoints" / self.job)

    @contextmanager
    def writer(self):
        with (
            store.exclusive(self.folder(self.left) / "worker.lock"),
            store.exclusive(self.folder(self.right) / "worker.lock"),
        ):
            yield

    def candidates(self):
        by_step = {}
        for label, v in (("primary", self.left), ("backup", self.right)):
            p = self.folder(v)
            require(store.digest(store.safe_path(p / "identity.json")) == self.signature, "identity changed")
            for path in p.glob("*.npz"):
                match = FILENAME.fullmatch(path.name)
                require(match and int(match[1]) > 0, "unknown checkpoint file")
                by_step.setdefault(int(match[1]), []).append((path, match[2], label))
        return by_step

    def latest(self):
        candidates = self.candidates()
        self.recovery = None
        for step in sorted(candidates, reverse=True):
            good = {}
            for path, h, label in candidates[step]:
                try:
                    require(store.safe_path(path).stat().st_size <= MAX_BYTES, "oversized checkpoint")
                    raw = path.read_bytes()
                    if store.sha(raw) != h:
                        continue
                    if h not in good:
                        good[h] = [decode(raw, self.signature, step), []]
                    good[h][1].append(label)
                except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile, EOFError):
                    continue
            require(len(good) <= 1, "diverging checkpoints, manual review required")
            if good:
                result, copies = next(iter(good.values()))
                self.recovery = {
                    "step": step,
                    "highest": max(candidates),
                    "copies": copies,
                    "hash": next(iter(good)),
                }
                return result
        require(not candidates, "all snapshots corrupt, refusing a silent restart")
        return None

    def save(self, step, state, arrays):
        require(
            type(step) is int and 1 <= step <= 99999999 and isinstance(state, dict), "invalid training step"
        )
        numeric(arrays)
        head = store.encode(
            {"step": step, "state": state, "id": self.signature, "schema": 1, "revision": uuid.uuid4().hex}
        )
        require(len(head) <= 262144, "oversized training metadata")
        stream = io.BytesIO()
        np.savez(stream, header=np.frombuffer(head, dtype=np.uint8), **arrays)
        raw = stream.getvalue()
        require(len(raw) <= MAX_BYTES, "oversized snapshot")
        h = store.sha(raw)
        name = f"{step:08d}-{h}.npz"
        with store.exclusive(self.folder(self.left) / "publish.lock"):
            candidates = self.candidates()
            if candidates and max(candidates) >= step:
                previous = self.latest()
                require(previous and step > previous[0], "non-monotonic checkpoint")
            # Each file is independently recoverable, even when a crash separates the two writes.
            for v in (self.right, self.left):
                store.publish_file(self.folder(v) / name, data=raw)
        return h
