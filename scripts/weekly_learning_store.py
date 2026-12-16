"""Local research journal. One writer, immutable payloads, atomic non-replacing records."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
from threading import get_ident
from uuid import uuid4

HEX = re.compile(r"[a-f0-9]{64}")
ZERO = "0"*64


def encode(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False,
                       separators=(",", ":"))+"\n").encode("ascii")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def publish(path, raw):
    """Flush first. A crash leaves an ignored pending file or a complete final entry."""
    path = Path(path)
    temp = path.with_name("." + uuid4().hex + ".pending")
    with temp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        if os.name == "nt":
            os.rename(temp, path)  # Windows fails if target exists.
        else:
            os.link(temp, path)
            parent = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def exclusive(root):
    """A kernel lock, never a PID heuristic. Process exit releases it on both platforms."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("A research writer is already active") from e
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class Journal:
    """Follow/pin affects research inspection only. It never modifies scored predictions."""

    def __init__(self, root, protocol):
        self.root, self.protocol = Path(root), protocol
        self.events = self.root / "events"
        self.packs = self.root / "packs"
        self._owner = None
        self.reload()

    def reload(self):
        self.head, self.pin, self.count = ZERO, None, 0
        self.versions = {}
        for path in sorted(self.events.glob("*.json")):
            raw = path.read_bytes()
            stamp = digest(raw)
            if path.name != self._filename(stamp):
                raise ValueError("Missing, duplicate or corrupted journal entry")
            self._apply(json.loads(raw), stamp)

    def _filename(self, stamp):
        return f"{self.count+1:08d}-{stamp}.json"

    @contextmanager
    def writer(self):
        with exclusive(self.root):
            self.reload()
            self.packs.mkdir(exist_ok=True)
            self.events.mkdir(exist_ok=True)
            self._owner = get_ident()
            try:
                yield self
            finally:
                self._owner = None

    @property
    def latest(self):
        return next(reversed(self.versions), None)

    @property
    def selected(self):
        return self.pin or self.latest

    def _apply(self, event, stamp):
        if (event["parent"] != self.head or event["protocol"] != self.protocol
                or event["seq"] != self.count+1):
            raise ValueError("Broken journal lineage")
        kind, key = event["kind"], event["key"]
        if kind == "trained":
            if (not HEX.fullmatch(key) or key in self.versions
                    or not (self.packs / (key+".json")).is_file()
                    or (self.latest and event["decision"] <= self.versions[self.latest]["decision"])):
                raise ValueError("Invalid version reference or out of order training")
            self.versions[key] = event
        elif kind == "pin" and key in self.versions:
            self.pin = key
        elif kind == "follow" and key is None:
            self.pin = None
        else:
            raise ValueError("Unknown journal transition")
        self.head, self.count = stamp, self.count+1

    def _append(self, kind, key, **fields):
        if self._owner != get_ident():
            raise RuntimeError("Writer lock required")
        event = dict(seq=self.count+1, parent=self.head, kind=kind, key=key,
                     protocol=self.protocol, **fields)
        blob = encode(event)
        stamp = digest(blob)
        # Validate before publishing. A failed write is never treated as a committed update.
        name = self.events / self._filename(stamp)
        self._apply(event, stamp)
        try:
            publish(name, blob)
        except BaseException:
            self.reload()
            raise

    def load(self, key):
        if key not in self.versions:
            raise ValueError("Unknown version")
        raw = (self.packs / (key+".json")).read_bytes()
        if digest(raw) != key:
            raise ValueError("Corrupted model payload")
        pack = json.loads(raw)
        if pack["protocol"] != self.protocol or pack["decision"] != self.versions[key]["decision"]:
            raise ValueError("Mismatched model header")
        return pack

    def record(self, pack, telemetry):
        if self._owner != get_ident():
            raise RuntimeError("Writer lock required")
        if pack["protocol"] != self.protocol or pack.get("previous") != self.latest:
            raise ValueError("Wrong pack lineage")
        if self.latest and pack["decision"] <= self.versions[self.latest]["decision"]:
            raise ValueError("Invalid version reference or out of order training")
        encode(telemetry)  # Reject non-serializable metadata before publishing a payload.
        raw = encode(pack)
        key = digest(raw)
        path = self.packs / (key+".json")
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError("Conflicting model payload")
        else:
            publish(path, raw)
        self._append("trained", key, decision=pack["decision"], telemetry=telemetry)
        return key

    def select(self, key):
        if self._owner != get_ident():
            raise RuntimeError("Writer lock required")
        if key is not None:
            self.load(key)
        if key != self.pin:
            self._append("pin" if key is not None else "follow", key)

    def verified(self):
        previous = None
        for key in self.versions:
            pack = self.load(key)
            if pack.get("previous") != previous:
                raise ValueError("Broken model lineage")
            yield key, pack
            previous = key
