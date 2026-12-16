"""Sealed supplemental Binance spot minute history for the Tide offline panel."""

import json
import socket
import ssl
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from http import client
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from scripts import spot_amplitude_public as public
from scripts import spot_model_store as store
from scripts import spot_severity_archives as severity

ROOT = Path("artifacts/dec16-tide-v1")
ASSETS = (
    "AXSUSDT",
    "GALAUSDT",
    "BTCUSDT",
    "LPTUSDT",
    "ETHUSDT",
    "MASKUSDT",
    "ROSEUSDT",
    "SNXUSDT",
)
DAYS = ("2026-12-11", "2026-12-12", "2026-12-13", "2026-12-14", "2026-12-15")
MINUTE_MS = 60_000
CHUNK_MINUTES = 720
BODY_LIMIT = 1_048_576
HOST = "data-api.binance.vision"
MANIFEST = "daily-history.json"
PROVENANCE = {
    "source": "Binance public historical Spot klines API",
    "official_archive_checksum": False,
    "integrity": "local SHA-256 of the unmodified API response body",
}
check = store.require


@dataclass(frozen=True)
class _Chunk:
    symbol: str
    day: str
    half: int

    @property
    def start(self):
        midnight = datetime.fromisoformat(self.day).replace(tzinfo=UTC)
        return int(midnight.timestamp()) * 1_000 + self.half * CHUNK_MINUTES * MINUTE_MS

    @property
    def request(self):
        start = self.start
        return "/api/v3/klines?" + urlencode(
            {
                "symbol": self.symbol,
                "interval": "1m",
                "startTime": start,
                "endTime": start + CHUNK_MINUTES * MINUTE_MS - 1,
                "limit": CHUNK_MINUTES,
                "timeZone": "0",
            }
        )

    @property
    def stem(self):
        return f"{self.symbol}-1m-{self.day}-{self.half}"


CHUNKS = tuple(
    _Chunk(symbol, day, half) for symbol in ASSETS for day in DAYS for half in (0, 1)
)


def _binding(p):
    check(
        isinstance(p, dict)
        and isinstance(p.get("assets"), list)
        and isinstance(p.get("days"), list)
        and tuple(p["assets"]) == ASSETS
        and tuple(p["days"]) == DAYS,
        "daily archive scope differs from the frozen asset or UTC day order",
    )
    protocol = severity._json_bytes(ROOT / "protocol.json", 262_144)
    seal = severity._json_bytes(ROOT / "sealed.json", 262_144)
    check(p == json.loads(protocol), "archive plan differs from the frozen protocol")
    model = store.safe_path(ROOT / "models/model.json")
    check(model.is_file(), "sealed model manifest missing")
    binding = {"protocol": store.sha(protocol), "model": store.digest(model)}
    receipt = json.loads(seal)
    check(
        isinstance(receipt, dict)
        and all(receipt.get(key) == digest for key, digest in binding.items()),
        "archive access requires a matching protocol and model seal",
    )
    return {**binding, "seal": store.sha(seal)}


class _Transient(RuntimeError):
    """A public history request can be retried with the same exact bounds."""


def _download(chunk):
    # Direct, certificate-checked HTTPS has no proxy, redirects, or auth handling.
    with closing(client.HTTPSConnection(HOST, timeout=8)) as connection:
        connection.request("GET", chunk.request)
        with connection.getresponse() as response:
            if response.status in (500, 502, 503, 504):
                raise _Transient(f"HTTP {response.status}")
            check(
                response.status == 200,
                f"daily candle endpoint returned HTTP {response.status}",
            )
            body = response.read(BODY_LIMIT + 1)
            check(len(body) <= BODY_LIMIT, "oversized daily candle response")
            if response.length not in (None, 0):
                raise client.IncompleteRead(body, response.length)
            check(bool(body), "empty daily candle response")
    return body


def _retrieve(chunk):
    for attempt in range(3):
        # All chunks are fetched serially under one root lock, including retries.
        time.sleep(0.25 * (attempt + 1))
        check(
            time.time_ns() // 1_000_000 >= chunk.start + CHUNK_MINUTES * MINUTE_MS,
            "daily history request would include an unclosed UTC minute",
        )
        try:
            return _download(chunk)
        except (
            _Transient,
            client.IncompleteRead,
            client.RemoteDisconnected,
            socket.gaierror,
            ssl.SSLEOFError,
            TimeoutError,
            ConnectionError,
        ) as error:
            if attempt == 2:
                detail = (
                    str(error)
                    if isinstance(error, _Transient)
                    else type(error).__name__
                )
                raise ValueError(
                    f"daily history unavailable for {chunk.stem}: {detail}"
                ) from error


def _rows(raw):
    return json.loads(raw, parse_constant=public._reject_constant)


def _decimal(value):
    check(type(value) in (str, int, Decimal), "malformed candle decimal")
    try:
        result = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("malformed candle decimal") from error
    check(result.is_finite(), "nonfinite candle decimal")
    return result


def _primary(raw, start):
    rows = _rows(raw)
    check(
        isinstance(rows, list) and len(rows) == CHUNK_MINUTES,
        "wrong daily candle count",
    )
    close = np.empty(CHUNK_MINUTES)
    tape = np.empty((CHUNK_MINUTES, 3))
    for index, row in enumerate(rows):
        check(isinstance(row, list) and len(row) == 12, "malformed daily candle row")
        opened = start + index * MINUTE_MS
        check(
            type(row[0]) is int
            and row[0] == opened
            and type(row[6]) is int
            and row[6] == opened + MINUTE_MS - 1,
            "daily candles do not cover the exact UTC millisecond minute grid",
        )
        first, high, low, last = map(public._price, row[1:5])
        check(
            low <= min(first, last) <= max(first, last) <= high,
            "inconsistent daily candle OHLC",
        )
        base, quote, taker_base, taker_quote, _ = map(
            _decimal, (row[5], row[7], *row[9:12])
        )
        check(
            0 <= taker_base <= base
            and 0 <= taker_quote <= quote
            and type(row[8]) is int
            and 0 <= row[8] <= 2**53
            and np.isfinite(
                [float(base), float(quote), float(taker_base), float(taker_quote)]
            ).all(),
            "invalid daily candle volume, taker volume, or trade count",
        )
        close[index] = last
        # Same tape as spot_edge_data.candle through spot_swing_archives._spot.
        tape[index] = (float(quote), float(taker_quote), row[8])
    return close, tape


def _ledger_prices(raw, start):
    """Read raw timestamps and closing prices independently of the tape parser."""
    rows = json.loads(raw, parse_float=Decimal, parse_constant=public._reject_constant)
    check(
        isinstance(rows, list) and len(rows) == CHUNK_MINUTES,
        "incomplete ledger price chunk",
    )
    prices = []
    expected = start
    for row in rows:
        check(isinstance(row, list) and len(row) == 12, "malformed ledger price row")
        begin, end = row[0], row[6]
        check(
            type(begin) is int
            and type(end) is int
            and begin == expected
            and end - begin == MINUTE_MS - 1,
            "invalid ledger price chronology",
        )
        price = float(_decimal(row[4]))
        check(np.isfinite(price) and price > 0, "invalid ledger closing price")
        prices.append(price)
        expected += MINUTE_MS
    return np.asarray(prices)


def _folder(binding):
    return ROOT / "daily-klines" / binding["seal"]


def _chunk_path(chunk, binding, digest):
    return _folder(binding) / f"{chunk.stem}-{store.checked_id(digest)}.json"


def _entry(chunk, size, digest):
    return {"url": f"https://{HOST}{chunk.request}", "bytes": size, "sha256": digest}


def _payload(path, digest):
    raw = severity._json_bytes(path, BODY_LIMIT)
    check(store.sha(raw) == digest, f"daily candle chunk hash mismatch: {path.name}")
    return raw


def _receipt(p):
    binding = _binding(p)
    receipt = json.loads(severity._json_bytes(ROOT / MANIFEST, 262_144))
    check(
        isinstance(receipt, dict)
        and receipt.get("schema") == "tide-daily-spot/v1"
        and receipt.get("source") == PROVENANCE
        and receipt.get("binding") == binding,
        "daily history receipt does not match its sealed source",
    )
    entries = receipt.get("files")
    check(
        isinstance(entries, list) and len(entries) == len(CHUNKS),
        "incomplete daily history receipt",
    )
    for chunk, row in zip(CHUNKS, entries, strict=True):
        check(
            isinstance(row, dict)
            and type(row.get("bytes")) is int
            and 0 < row["bytes"] <= BODY_LIMIT
            and row == _entry(chunk, row["bytes"], row.get("sha256")),
            "daily history receipt differs from the fixed request grid",
        )
        store.checked_id(row["sha256"])
    return receipt


def _retained(receipt):
    for chunk, row in zip(CHUNKS, receipt["files"], strict=True):
        path = _chunk_path(chunk, receipt["binding"], row["sha256"])
        raw = _payload(path, row["sha256"])
        check(
            len(raw) == row["bytes"], f"daily candle chunk size mismatch: {path.name}"
        )
        yield chunk, path, raw


def _existing(p):
    receipt = _receipt(p)
    for chunk, _, raw in _retained(receipt):
        _primary(raw, chunk.start)
    return receipt


def fetch(p):
    """Resume sealed closed-history intake and return only a complete verified receipt."""
    binding = _binding(p)
    manifest = store.safe_path(ROOT / MANIFEST)
    if manifest.exists():
        return _existing(p)
    check(
        time.time_ns() // 1_000_000 >= CHUNKS[-1].start + CHUNK_MINUTES * MINUTE_MS,
        "daily history window has not fully closed in UTC",
    )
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
                raw = _payload(saved[0], digest)
                _primary(raw, chunk.start)
            else:
                check(
                    _binding(p) == binding,
                    "daily history seal changed before retrieval",
                )
                raw = _retrieve(chunk)
                _primary(raw, chunk.start)
                digest = store.sha(raw)
                store.publish_file(
                    _chunk_path(chunk, binding, digest), data=raw, expected=digest
                )
            entries.append(_entry(chunk, len(raw), digest))
        check(_binding(p) == binding, "daily history seal changed during retrieval")
        store.publish_file(
            manifest,
            data=store.encode(
                {
                    "schema": "tide-daily-spot/v1",
                    "source": PROVENANCE,
                    "binding": binding,
                    "files": entries,
                }
            ),
        )
        return _existing(p)


def read(p):
    """Return 7,200 closes per asset and aligned quote/taker/trades tape."""
    groups = {symbol: [] for symbol in ASSETS}
    for chunk, _, raw in _retained(_receipt(p)):
        groups[chunk.symbol].append(_primary(raw, chunk.start))
    bars, tape = [], []
    for parts in groups.values():
        closes, trades = zip(*parts)
        bars.append(np.concatenate(closes))
        tape.append(np.concatenate(trades))
    return np.column_stack(bars), np.stack(tape, axis=1)


def independent_closes(p):
    """Recover the same 7,200 prices from the raw timestamp and close fields."""
    groups = {symbol: [] for symbol in ASSETS}
    for chunk, _, raw in _retained(_receipt(p)):
        groups[chunk.symbol].append(_ledger_prices(raw, chunk.start))
    return np.column_stack([np.concatenate(parts) for parts in groups.values()])


def paths(p):
    """Return verified, project-relative backup paths, excluding lock files."""
    receipt = _receipt(p)
    return [ROOT / MANIFEST, *(path for _, path, _ in _retained(receipt))]
