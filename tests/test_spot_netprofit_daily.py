"""Synthetic coverage for the isolated daily spot sidecar."""

import hashlib
import io
import stat
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import spot_netprofit_daily as daily


class Reader:
    def __init__(self, files):
        self.files = files
        self.calls = []

    def read(self, url, limit):
        self.calls.append((url, limit))
        return self.files[url]


def packed(name, day, close, defect=None):
    start = int(datetime(2026, 12, day, tzinfo=UTC).timestamp()) * 1_000_000
    rows = []
    for i in range(1_440):
        opening = start + i * 60_000_000
        rows.append([opening, close, close, close, close, 0, opening + 59_999_999, 0, 0, 0, 0, 0])
    if defect == "gap":
        rows.pop(20)
    if defect == "duplicate":
        rows[20] = rows[19]
    if defect == "close clock":
        rows[20][6] += 1
    if defect == "milliseconds":
        for row in rows:
            row[0] //= 1_000
            row[6] //= 1_000
    if defect == "ohlc":
        rows[20][2] = close - 1
    if defect == "nonfinite":
        rows[20][4] = "nan"
    if defect == "volume":
        rows[20][5] = -1
    if defect == "count":
        rows[20][8] = 1.5
    csv = "\n".join(",".join(map(str, row)) for row in rows) + "\n"
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name if defect != "traversal" else f"../{name}", csv)
        if defect == "extra member":
            archive.writestr("extra.csv", csv)
    return output.getvalue()


def member(day, asset):
    return f"{asset}-1m-2026-12-{day:02d}"


def url_for(day, asset):
    return f"https://data.binance.vision/data/spot/daily/klines/{asset}/1m/{member(day, asset)}.zip"


def add(files, url, archive):
    files[url] = archive
    name = url.rsplit("/", 1)[1]
    files[url + ".CHECKSUM"] = f"{hashlib.sha256(archive).hexdigest()}  {name}\n".encode("ascii")


@pytest.fixture(scope="module")
def files():
    data = {}
    for day in range(1, 13):
        for column, asset in enumerate(daily.ASSETS):
            archive = packed(member(day, asset) + ".csv", day, 100 * day + column)
            add(data, url_for(day, asset), archive)
    return data


def test_full_panel_and_idempotent_fetch(tmp_path, files):
    target = tmp_path / "archives"
    reader = Reader(files)
    entries = daily.fetch(target, reader)
    assert len(entries) == 96
    assert len(reader.calls) == 192
    assert reader.calls[:2] == [
        (url_for(1, "ADAUSDT") + ".CHECKSUM", 512),
        (url_for(1, "ADAUSDT"), 8_000_000),
    ]
    assert entries[-1]["url"] == url_for(12, "XRPUSDT")
    assert len(list(target.iterdir())) == 192
    reread = Reader({})
    assert daily.fetch(target, reread) == entries
    assert reread.calls == []
    result = daily.panel(target, list(reversed(entries)))
    assert result.shape == (17_280, 8)
    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    expected = 100 * np.repeat(np.arange(1, 13), 1_440)[:, None] + np.arange(8)
    np.testing.assert_array_equal(result, expected)


def test_wrong_checksum_leaves_first_pair_unwritten(tmp_path, files):
    changed = files.copy()
    first = url_for(1, "ADAUSDT")
    changed[first] = b"mismatched bytes"
    with pytest.raises(ValueError, match="official archive digest"):
        daily.fetch(tmp_path, Reader(changed))
    assert not list(tmp_path.iterdir())


def test_cached_zip_is_never_replaced_on_mismatch(tmp_path, files):
    path = tmp_path / (member(1, "ADAUSDT") + ".zip")
    path.write_bytes(b"preexisting bytes")
    with pytest.raises(ValueError, match="official archive digest"):
        daily.fetch(tmp_path, Reader(files))
    assert path.read_bytes() == b"preexisting bytes"


def test_panel_rechecks_inventory_and_local_checksum(tmp_path, files):
    entries = daily.fetch(tmp_path, Reader(files))
    with pytest.raises(ValueError, match="incomplete daily inventory"):
        daily.panel(tmp_path, entries[:-1])
    with pytest.raises(ValueError, match="foreign, duplicate"):
        daily.panel(tmp_path, [entries[0], *entries[:-1]])
    invalid = [{**entries[0], "url": url_for(13, "ADAUSDT")}, *entries[1:]]
    with pytest.raises(ValueError, match="foreign, duplicate"):
        daily.panel(tmp_path, invalid)
    invalid = [{**entries[0], "bytes": entries[0]["bytes"] + 1}, *entries[1:]]
    with pytest.raises(ValueError, match="daily receipt or checksum mismatch"):
        daily.panel(tmp_path, invalid)
    seal = tmp_path / (member(1, "ADAUSDT") + ".zip.CHECKSUM")
    seal.write_bytes(b"a" * 64 + b"  ADAUSDT-1m-2026-12-01.zip\n")
    with pytest.raises(ValueError, match="daily receipt or checksum mismatch"):
        daily.panel(tmp_path, entries)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("not zip", "invalid archive CSV"),
        ("extra member", "unexpected ZIP contents"),
        ("traversal", "unexpected ZIP contents"),
        ("gap", "invalid daily rows"),
        ("duplicate", "incorrect UTC microsecond clock"),
        ("close clock", "incorrect UTC microsecond clock"),
        ("milliseconds", "incorrect UTC microsecond clock"),
        ("nonfinite", "invalid daily rows"),
        ("ohlc", "invalid OHLC"),
        ("volume", "invalid OHLC"),
        ("count", "invalid OHLC"),
    ],
)
def test_fetch_does_not_parse_and_panel_rejects_invalid_rows(tmp_path, files, defect, message):
    changed = files.copy()
    first = member(1, "ADAUSDT")
    content = b"not a zip" if defect == "not zip" else packed(first + ".csv", 1, 100, defect)
    add(changed, url_for(1, "ADAUSDT"), content)
    entries = daily.fetch(tmp_path, Reader(changed))
    assert len(entries) == 96
    with pytest.raises(ValueError, match=message):
        daily.panel(tmp_path, entries)


def test_symlink_archive_and_ancestor_rejected(tmp_path, files, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    link = tmp_path / "link"
    archive = tmp_path / (member(1, "ADAUSDT") + ".zip.CHECKSUM")
    try:
        link.symlink_to(source, target_is_directory=True)
        archive.symlink_to(tmp_path / "missing")
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        # Standard Windows users may lack the symlink privilege. Test
        # the directory reparse and dangling link metadata in that case.
        real_lstat = Path.lstat

        def observe(path):
            if path == link:
                return SimpleNamespace(
                    st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
                )
            if path == archive:
                return SimpleNamespace(st_mode=stat.S_IFLNK)
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", observe)
    with pytest.raises(ValueError, match="redirected archive path"):
        daily.fetch(link / "child", Reader(files))
    with pytest.raises(ValueError, match="redirected archive path"):
        daily.fetch(tmp_path, Reader(files))


def test_hardlinked_checksum_not_written(tmp_path, files):
    source = tmp_path / "protected"
    source.write_bytes(b"do not alter")
    target = tmp_path / (member(1, "ADAUSDT") + ".zip.CHECKSUM")
    target.hardlink_to(source)
    with pytest.raises(ValueError, match="unsafe archive file"):
        daily.fetch(tmp_path, Reader(files))
    assert source.read_bytes() == target.read_bytes() == b"do not alter"
