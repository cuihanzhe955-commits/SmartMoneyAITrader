"""Paper input integrity: offline substitutes for the two public ZIP responses."""
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest
import sys

from scripts import fetch_weekly_pilot as pilot
from scripts import fetch_weekly_spot as history


def daily_file(name, opened):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(name[:-4] + ".csv",
                         f"{opened},1,1,1,1,10,{opened + 86400000 - 1},10,2,0,0,0\n")
    return data.getvalue()


@pytest.mark.parametrize("assets", [["BTCUSDT", "BTCUSDT"], ["XRPUSDT"], []])
def test_no_new_symbols_or_duplicates(assets, tmp_path):
    with pytest.raises(ValueError, match="distinct pilot symbols"):
        pilot.fetch(tmp_path, assets, date(2024, 1, 1), date(2024, 1, 2))


def test_current_day_and_future_forbidden(tmp_path):
    today = datetime.now(UTC).date()
    with pytest.raises(ValueError, match="completed UTC"):
        pilot.fetch(tmp_path, ["BTCUSDT"], today, today + timedelta(days=1))


def test_no_network_on_repeat_and_changed_zip_blocked(monkeypatch, tmp_path):
    name = "BTCUSDT-1d-2024-01-01.zip"
    symbol, d = "BTCUSDT", date(2024, 1, 1)
    contents = daily_file(name, 1704067200000)
    checksum = f"{sha256(contents).hexdigest()}  {name}\n".encode()
    url = f"{pilot.DATA}/daily/klines/{symbol}/1d/{name}"
    downloads = {url: contents, url + ".CHECKSUM": checksum}
    monkeypatch.setattr(pilot, "download", lambda link, _: downloads.pop(link))
    archive = pilot.acquire(tmp_path, symbol, d)
    receipt = archive.with_suffix(".zip.receipt.json")
    evidence = receipt.read_bytes()
    assert not downloads
    assert pilot.acquire(tmp_path, symbol, d) == archive
    assert evidence == receipt.read_bytes()
    archive.write_bytes(b"altered")
    with pytest.raises(ValueError, match="digest"):
        pilot.acquire(tmp_path, symbol, d)


def test_wrong_publisher_filename_cannot_leave_receipts(monkeypatch, tmp_path):
    name = "BTCUSDT-1d-2024-01-01.zip"
    contents = daily_file(name, 1704067200000)
    checksum = f"{sha256(contents).hexdigest()}  wrong.zip\n".encode()
    monkeypatch.setattr(pilot, "download", lambda u, _: checksum if u.endswith("CHECKSUM") else contents)
    with pytest.raises(ValueError, match="publisher checksum"):
        pilot.acquire(tmp_path, "BTCUSDT", date(2024, 1, 1))
    assert not list(tmp_path.iterdir())


def test_supplement_does_not_silently_fill_a_missing_monthly_day():
    name = "ETHUSDT-1d-2024-01.zip"
    with pytest.raises(ValueError, match="missing"):
        history.verify_days(daily_file(name, 1704067200000), date(2024, 1, 1), name)


def test_partial_refresh_never_replaces_primary_manifest(tmp_path, monkeypatch):
    path = tmp_path / "data-manifest.json"
    path.write_bytes(b"[]")
    monkeypatch.setattr(sys, "argv", ["collector", str(tmp_path)])
    monkeypatch.setattr(history, "months", lambda: [date(2024, 1, 1)])

    def partial(destination, symbol, month):
        if symbol == "ETHUSDT":
            raise ValueError("missing archive")
        return {"symbol": symbol, "month": "2024-01", "days": 31}

    monkeypatch.setattr(history, "acquire", partial)
    assert history.main()
    assert path.read_bytes() == b"[]"
