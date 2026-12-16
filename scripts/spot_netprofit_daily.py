"""Frozen December 2026 spot archive sidecar for the existing offline study."""

from __future__ import annotations

import hashlib
import re
import stat
import zipfile
import zlib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from scripts import spot_shadow_data as ds
from scripts.spot_amplitude_data import ASSETS
from scripts.spot_shadow_tail_data import checksum, retain

BASE = "https://data.binance.vision/data/spot/daily/klines/"
DAYS = tuple(date(2026, 12, 1) + timedelta(days=i) for i in range(12))
MINUTES = 1_440
MINUTE_US = 60_000_000
ZIP_LIMIT = 8_000_000
CHECKSUM_LIMIT = 512
CSV_LIMIT = 2_000_000


def _archives():
    for day in DAYS:
        for column, symbol in enumerate(ASSETS):
            name = f"{symbol}-1m-{day}.zip"
            yield day, column, name, f"{BASE}{symbol}/1m/{name}"


def _stat(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    ds.check(
        not stat.S_ISLNK(info.st_mode)
        and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
        f"redirected archive path: {path}",
    )
    return info


def _folder(folder, *, create):
    folder = Path(folder)
    ds.check(
        ".." not in folder.parts and not (folder.drive and not folder.root), "unsafe archive folder"
    )
    folder = folder.absolute()
    for part in reversed((folder, *folder.parents)):
        info = _stat(part)
        ds.check(info is None or stat.S_ISDIR(info.st_mode), f"not an archive folder: {part}")
        ds.check(create or info is not None, f"missing archive folder: {part}")
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def _file(path, limit):
    info = _stat(path)
    if info is not None:
        ds.check(
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= limit,
            f"unsafe archive file or size: {path.name}",
        )
    return info


def _bytes(path, url, limit, reader):
    info = _file(path, limit)
    content = path.read_bytes() if info is not None else reader.read(url, limit)
    ds.check(type(content) is bytes and 0 < len(content) <= limit, f"invalid byte response: {path.name}")
    return content


def fetch(folder: Path, reader) -> list[dict]:
    """Retain verified ZIP/checksum pairs; reader.read(url, limit) returns bytes."""
    folder = _folder(folder, create=True)
    entries = []
    for _, _, name, url in _archives():
        path = folder / name
        seal = folder / f"{name}.CHECKSUM"
        raw = _bytes(seal, url + ".CHECKSUM", CHECKSUM_LIMIT, reader)
        content = _bytes(path, url, ZIP_LIMIT, reader)
        expected = checksum(raw, name)
        ds.check(hashlib.sha256(content).hexdigest() == expected, f"official archive digest: {name}")
        retain(path, content)
        retain(seal, raw)
        entries.append({"url": url, "bytes": len(content), "sha256": expected})
    return entries


def _inventory(entries, urls):
    ds.check(isinstance(entries, list) and len(entries) == len(urls), "incomplete daily inventory")
    by_url = {}
    for item in entries:
        ds.check(
            isinstance(item, dict) and item.keys() == {"url", "bytes", "sha256"}, "invalid daily receipt"
        )
        url, size, digest = item["url"], item["bytes"], item["sha256"]
        ds.check(
            isinstance(url, str)
            and url in urls
            and url not in by_url
            and type(size) is int
            and 0 < size <= ZIP_LIMIT
            and isinstance(digest, str)
            and re.fullmatch("[0-9a-f]{64}", digest) is not None,
            "foreign, duplicate or invalid daily archive receipt",
        )
        by_url[url] = item
    return by_url


def _read_closes(path, day):
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            ds.check(
                len(members) == 1
                and members[0].filename == path.stem + ".csv"
                and 0 < members[0].file_size <= CSV_LIMIT
                and not stat.S_ISLNK(members[0].external_attr >> 16),
                f"unexpected ZIP contents: {path.name}",
            )
            with archive.open(members[0]) as csv:
                rows = np.loadtxt(csv, delimiter=",", comments=None, converters={0: int, 6: int})
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError, ValueError, zlib.error) as error:
        raise ValueError(f"invalid archive CSV for {path.name}: {error}") from error

    ds.check(rows.shape == (MINUTES, 12) and np.isfinite(rows).all(), f"invalid daily rows: {path.name}")
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1_000_000
    opens = start + np.arange(MINUTES, dtype=np.int64) * MINUTE_US
    ds.check(
        np.array_equal(rows[:, 0], opens) and np.array_equal(rows[:, 6], opens + MINUTE_US - 1),
        f"incorrect UTC microsecond clock: {path.name}",
    )
    ds.check(
        (rows[:, 3] > 0).all()
        and (rows[:, 3] <= np.minimum(rows[:, 1], rows[:, 4])).all()
        and (rows[:, 2] >= np.maximum(rows[:, 1], rows[:, 4])).all()
        and (rows[:, [5, 7, 8, 9, 10]] >= 0).all()
        and (rows[:, 8] == np.floor(rows[:, 8])).all(),
        f"invalid OHLC, volume or trade count: {path.name}",
    )
    return rows[:, 4]


def panel(folder: Path, entries: list) -> np.ndarray:
    """Return UTC-minute closes in ASSETS order after checking every local archive."""
    folder = _folder(folder, create=False)
    archives = tuple(_archives())
    by_url = _inventory(entries, {url for _, _, _, url in archives})
    output = np.empty((len(DAYS) * MINUTES, len(ASSETS)), dtype=np.float64)
    for day, column, name, url in archives:
        path = folder / name
        seal = folder / f"{name}.CHECKSUM"
        info = _file(path, ZIP_LIMIT)
        ds.check(
            info is not None and _file(seal, CHECKSUM_LIMIT) is not None, f"missing daily pair: {name}"
        )
        expected = checksum(seal.read_bytes(), name)
        actual = {"url": url, "bytes": info.st_size, "sha256": ds.digest(path)}
        ds.check(
            actual["sha256"] == expected and ds.encode(actual) == ds.encode(by_url[url]),
            f"daily receipt or checksum mismatch: {name}",
        )
        start = (day - DAYS[0]).days * MINUTES
        output[start : start + MINUTES, column] = _read_closes(path, day)
    return output
