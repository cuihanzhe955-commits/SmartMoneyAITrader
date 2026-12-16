"""Read the sealed, fixed UTC supplement for the spread replay."""

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_tide_day as tide

ROOT = Path("artifacts/dec16-spread-v1")
ASSETS = (
    "CELOUSDT",
    "FETUSDT",
    "BTCUSDT",
    "PENDLEUSDT",
    "ETHUSDT",
    "RENDERUSDT",
    "WLDUSDT",
    "XVSUSDT",
)
START = int(datetime(2026, 12, 11, 5, tzinfo=UTC).timestamp()) * 1000
MINUTES = 7200
END = START + MINUTES * tide.MINUTE_MS
MANIFEST = "daily-history.json"
SCHEMA = "spread-daily-spot/v1"
PROVENANCE = tide.PROVENANCE.copy()
check = store.require


@dataclass(frozen=True)
class _Chunk:
    symbol: str
    start: int

    @property
    def request(self):
        return "/api/v3/klines?" + urlencode(
            {
                "symbol": self.symbol,
                "interval": "1m",
                "startTime": self.start,
                "endTime": self.start + tide.CHUNK_MINUTES * tide.MINUTE_MS - 1,
                "limit": tide.CHUNK_MINUTES,
                "timeZone": "0",
            }
        )

    @property
    def stem(self):
        return f"{self.symbol}-1m-{self.start}"


CHUNKS = tuple(
    _Chunk(symbol, start)
    for symbol in ASSETS
    for start in range(START, END, tide.CHUNK_MINUTES * tide.MINUTE_MS)
)


def _binding(p):
    check(isinstance(p, dict), "invalid plan")
    check(
        p.get("assets") == list(ASSETS)
        and type(p.get("recent_start_ms")) is int
        and p["recent_start_ms"] == START
        and type(p.get("recent_minutes")) is int
        and p["recent_minutes"] == MINUTES,
        "daily history scope differs from fixed UTC window",
    )
    permissions = p.get("permissions")
    check(
        isinstance(permissions, dict)
        and bool(permissions)
        and all(value is False for value in permissions.values()),
        "daily history requires offline research permissions",
    )
    protocol = tide.severity._json_bytes(ROOT / "protocol.json", 262_144)
    seal = tide.severity._json_bytes(ROOT / "sealed.json", 262_144)
    check(
        store.encode(p) == store.encode(json.loads(protocol)),
        "daily plan differs from protocol",
    )
    model = store.safe_path(ROOT / "models/model.json")
    check(model.is_file(), "sealed model manifest missing")
    binding = {"protocol": store.sha(protocol), "model": store.digest(model)}
    receipt = json.loads(seal)
    check(
        isinstance(receipt, dict)
        and all(receipt.get(k) == v for k, v in binding.items()),
        "daily history requires a matching protocol and model seal",
    )
    return {**binding, "seal": store.sha(seal)}


def _folder(binding):
    return ROOT / "daily-klines" / binding["seal"]


def _chunk_path(chunk, binding, digest):
    return _folder(binding) / f"{chunk.stem}-{store.checked_id(digest)}.json"


def _receipt(p):
    binding = _binding(p)
    receipt = json.loads(tide.severity._json_bytes(ROOT / MANIFEST, 262_144))
    check(
        isinstance(receipt, dict)
        and receipt.get("schema") == SCHEMA
        and receipt.get("source") == PROVENANCE
        and receipt.get("binding") == binding,
        "invalid daily history receipt binding or provenance",
    )
    rows = receipt.get("files")
    check(
        isinstance(rows, list) and len(rows) == len(CHUNKS),
        "incomplete daily history receipt",
    )
    for chunk, row in zip(CHUNKS, rows, strict=True):
        check(
            isinstance(row, dict)
            and type(row.get("bytes")) is int
            and 0 < row["bytes"] <= tide.BODY_LIMIT
            and row == tide._entry(chunk, row["bytes"], row.get("sha256")),
            "daily history receipt differs from fixed request grid",
        )
        store.checked_id(row["sha256"])
    return receipt


def _verified_chunks(receipt):
    for chunk, row in zip(CHUNKS, receipt["files"], strict=True):
        path = _chunk_path(chunk, receipt["binding"], row["sha256"])
        raw = tide._payload(path, row["sha256"])
        check(
            len(raw) == row["bytes"], f"daily candle chunk size mismatch: {path.name}"
        )
        yield chunk, path, raw


def _existing(p):
    receipt = _receipt(p)
    for chunk, _, raw in _verified_chunks(receipt):
        tide._primary(raw, chunk.start)
    return receipt


def fetch(p):
    """Retrieve only declared closed historical klines, resuming verified chunks."""
    binding = _binding(p)
    check(
        time.time_ns() // 1_000_000 >= END, "daily history window has not closed in UTC"
    )
    manifest = store.safe_path(ROOT / MANIFEST)
    if manifest.exists():
        return _existing(p)
    with store.exclusive(ROOT / "daily-history.lock.txt"):
        if manifest.exists():
            return _existing(p)
        folder = store.safe_path(_folder(binding))
        entries = []
        for chunk in CHUNKS:
            saved = list(folder.glob(f"{chunk.stem}-*.json"))
            check(len(saved) <= 1, f"conflicting partial chunks: {chunk.stem}")
            if saved:
                digest = store.checked_id(saved[0].stem.removeprefix(chunk.stem + "-"))
                raw = tide._payload(saved[0], digest)
                tide._primary(raw, chunk.start)
            else:
                check(_binding(p) == binding, "daily seal changed before retrieval")
                raw = tide._retrieve(chunk)
                tide._primary(raw, chunk.start)
                digest = store.sha(raw)
                store.publish_file(
                    _chunk_path(chunk, binding, digest), data=raw, expected=digest
                )
            entries.append(tide._entry(chunk, len(raw), digest))
        check(_binding(p) == binding, "daily seal changed during retrieval")
        store.publish_file(
            manifest,
            data=store.encode(
                {
                    "schema": SCHEMA,
                    "source": PROVENANCE,
                    "binding": binding,
                    "files": entries,
                }
            ),
        )
        return _existing(p)


def read(p):
    """Read 7,200 closes and aligned quote/taker/trades tape per asset."""
    groups = {symbol: [] for symbol in ASSETS}
    for chunk, _, raw in _verified_chunks(_receipt(p)):
        groups[chunk.symbol].append(tide._primary(raw, chunk.start))
    bars, tape = [], []
    for items in groups.values():
        closes, trades = zip(*items, strict=True)
        bars.append(np.concatenate(closes))
        tape.append(np.concatenate(trades))
    return np.column_stack(bars), np.stack(tape, axis=1)


def independent_closes(p):
    """Read the timestamps and closes through the independent ledger parser."""
    groups = {symbol: [] for symbol in ASSETS}
    for chunk, _, raw in _verified_chunks(_receipt(p)):
        groups[chunk.symbol].append(tide._ledger_prices(raw, chunk.start))
    return np.column_stack([np.concatenate(parts) for parts in groups.values()])


def retained(p):
    """Return the verified manifest and 80 project-relative raw chunk paths."""
    return [ROOT / MANIFEST, *(path for _, path, _ in _verified_chunks(_receipt(p)))]
