"""Offline tests for monthly spot archive integrity checks."""

import hashlib
import zipfile
from calendar import monthrange
from datetime import datetime, timezone

import numpy as np
import pytest

from scripts import spot_shadow_tail_data as tail


def monthly_rows(year, month, ticks_per_second):
    start = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp()) * ticks_per_second
    minute = 60 * ticks_per_second
    minute_count = monthrange(year, month)[1] * 24 * 60
    rows = np.tile(
        np.array([0, 100, 104, 98, 101, 6, 0, 603, 3, 2, 202, 0], dtype=np.float64),
        (minute_count, 1),
    )
    rows[:, 0] = start + np.arange(minute_count, dtype=np.int64) * minute
    rows[:, 6] = rows[:, 0] + minute - 1
    rows[-1, 4] = 103
    return rows


@pytest.mark.parametrize(
    ("year", "ticks_per_second", "days"),
    [(2024, 1_000, 29), (2025, 1_000_000, 28)],
)
def test_validate_complete_month(year, ticks_per_second, days):
    rows = monthly_rows(year, 2, ticks_per_second)
    closes = tail.validate_rows(rows, f"{year}-02")

    assert closes.shape == (days * 1440,)
    np.testing.assert_array_equal(closes, rows[:, 4])
    assert closes[0] == 101
    assert closes[-1] == 103
    assert not np.shares_memory(closes, rows)


def test_validate_rejects_missing_minute():
    rows = monthly_rows(2024, 2, 1_000)
    with pytest.raises(ValueError, match="missing minute"):
        tail.validate_rows(rows[1:], "2024-02")


def test_validate_rejects_wrong_timestamp_units():
    rows = monthly_rows(2025, 2, 1_000)
    with pytest.raises(ValueError, match="open/close clock"):
        tail.validate_rows(rows, "2025-02")


def test_validate_rejects_duplicate_minute():
    rows = monthly_rows(2024, 2, 1_000)
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="duplicate"):
        tail.validate_rows(rows, "2024-02")


@pytest.mark.parametrize(
    ("column", "value", "error"),
    [
        (6, 0, "open/close clock"),
        (4, np.nan, "non-finite"),
        (5, np.inf, "non-finite"),
        (2, 99, "invalid price/volume"),
        (3, 102, "invalid price/volume"),
        (3, 0, "invalid price/volume"),
        (5, -1, "invalid price/volume"),
    ],
)
def test_validate_rejects_corrupt_values(column, value, error):
    rows = monthly_rows(2024, 2, 1_000)
    rows[1, column] = value
    with pytest.raises(ValueError, match=error):
        tail.validate_rows(rows, "2024-02")


@pytest.mark.parametrize("marker", ["", "*"])
def test_checksum_parses_matching_archive(marker):
    name = "BTCUSDT-1m-2025-02.zip"
    digest = hashlib.sha256(b"local archive fixture").hexdigest()
    raw = f"{digest}  {marker}{name}\n".encode("ascii")

    assert tail.checksum(raw, name) == digest


@pytest.mark.parametrize("digest, name", [("a" * 64, "wrong.zip"), ("g" * 64, "right.zip")])
def test_checksum_rejects_mismatched_name_or_digest(digest, name):
    with pytest.raises(ValueError, match="checksum file mismatch"):
        tail.checksum(f"{digest}  {name}\n".encode("ascii"), "right.zip")


def test_archive_url_builds_public_monthly_path():
    assert tail.archive_url("BTCUSDT", "2025-02") == (
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2025-02.zip"
    )


@pytest.mark.parametrize(
    ("symbol", "month"),
    [
        ("../BTCUSDT", "2025-02"),
        ("BTCUSDT/1m", "2025-02"),
        ("btcusdt", "2025-02"),
        ("BTCUSDT", "2025-13"),
        ("BTCUSDT", "2025-02/../../other"),
        ("BTCUSDT", "2025-02\n"),
    ],
)
def test_archive_url_rejects_unsafe_monthly_keys(symbol, month):
    with pytest.raises(ValueError, match="invalid monthly key"):
        tail.archive_url(symbol, month)


def test_retain_keeps_existing_bytes(tmp_path):
    path = tmp_path / "archive.zip"
    tail.retain(path, b"original")
    tail.retain(path, b"original")

    with pytest.raises(ValueError, match="existing file differs"):
        tail.retain(path, b"replacement")

    assert path.read_bytes() == b"original"


def test_series_rejects_wrong_digest_before_opening_archive(tmp_path):
    path = tmp_path / "BTCUSDT-1m-2024-02.zip"
    contents = b"invalid archive"
    path.write_bytes(contents)
    wrong_digest = hashlib.sha256(b"other archive").hexdigest()
    entry = {"bytes": len(contents), "sha256": wrong_digest}

    with pytest.raises(ValueError, match="unverified risk data"):
        tail.series(path, entry, "2024-02")


def test_series_rejects_invalid_zip_even_with_matching_digest(tmp_path):
    path = tmp_path / "BTCUSDT-1m-2024-02.zip"
    contents = b"invalid archive"
    path.write_bytes(contents)
    entry = {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}

    with pytest.raises(zipfile.BadZipFile):
        tail.series(path, entry, "2024-02")


def test_series_rejects_unexpected_zip_member(tmp_path):
    path = tmp_path / "BTCUSDT-1m-2024-02.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../unexpected.csv", "1,2,3")
    contents = path.read_bytes()
    entry = {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}

    with pytest.raises(ValueError, match="unexpected ZIP contents"):
        tail.series(path, entry, "2024-02")
