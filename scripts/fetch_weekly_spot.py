"""Collect and verify Binance public 1d spot archives for the frozen study."""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from io import BytesIO, TextIOWrapper
from pathlib import Path

from scripts.fetch_dated_basis_archives import (
    CHECKSUM, MAX_UNCOMPRESSED_BYTES, MAX_ZIP_BYTES, ORIGIN, download, write_new,
)

SYMBOLS = ("BTCUSDT", "ETHUSDT")
PERIODS = ((date(2018, 1, 1), date(2022, 4, 1)), (date(2023, 4, 1), date(2023, 10, 1)))
ARCHIVE_DIR = Path("artifacts/dec12-weekly-spot/market")


def months():
    for first, end in PERIODS:
        while first < end:
            yield first
            first = (first.replace(day=28) + timedelta(days=4)).replace(day=1)


def day_name(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).date().isoformat()


def verify_days(payload, month, filename):
    first = int(datetime(month.year, month.month, 1, tzinfo=UTC).timestamp())
    days = calendar.monthrange(month.year, month.month)[1]
    expected = list(range(first, first + days * 86_400, 86_400))
    observed = []
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if (len(members) != 1 or members[0].filename != filename.removesuffix(".zip") + ".csv"
                or members[0].file_size > MAX_UNCOMPRESSED_BYTES):
            raise ValueError("Unexpected archive contents")
        with archive.open(members[0]) as stream:
            rows = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig"))
            for row in rows:
                opened, closed = int(row[0]), int(row[6])
                scale = 1_000_000 if opened >= 100_000_000_000_000 else 1000
                if opened % (86_400 * scale) or closed + 1 != opened + 86_400 * scale:
                    raise ValueError(f"Invalid UTC day boundaries at epoch {opened}")
                observed.append(opened // scale)
    if expected != observed:
        missing = ", ".join(day_name(t) for t in sorted(set(expected) - set(observed)))
        extra = ", ".join(day_name(t) for t in sorted(set(observed) - set(expected)))
        detail = f"missing [{missing}], extra [{extra}]"
        raise ValueError(f"Nonconsecutive, out-of-order or duplicated UTC days ({detail})")
    return days


def acquire(destination, symbol, month):
    period = month.strftime("%Y-%m")
    filename = f"{symbol}-1d-{period}.zip"
    url = f"{ORIGIN}/spot/monthly/klines/{symbol}/1d/{filename}"
    payload_path = destination / filename
    check_path = payload_path.with_suffix(".zip.CHECKSUM")
    checksum = check_path.read_bytes() if check_path.exists() else download(url + ".CHECKSUM", 1024)
    claim = CHECKSUM.fullmatch(checksum.strip())
    if claim is None or claim[2].decode("ascii") != filename:
        raise ValueError("Publisher checksum does not name the requested archive")
    payload = payload_path.read_bytes() if payload_path.exists() else download(url, MAX_ZIP_BYTES)
    sha256 = hashlib.sha256(payload).hexdigest()
    if sha256 != claim[1].decode("ascii").lower():
        raise ValueError("Archive SHA-256 does not match publisher checksum")
    days = verify_days(payload, month, filename)
    write_new(payload_path, payload)
    write_new(check_path, checksum)
    return {"symbol": symbol, "month": period, "sha256": sha256, "file": filename,
            "url": url, "days": days}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=ARCHIVE_DIR)
    destination = parser.parse_args().destination
    destination.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    jobs = [(symbol, month) for symbol in SYMBOLS for month in months()]
    with ThreadPoolExecutor(max_workers=10) as pool:
        work = {pool.submit(acquire, destination, symbol, month): (symbol, month) for symbol, month in jobs}
        for future in as_completed(work):
            symbol, month = work[future]
            try:
                records.append(future.result())
            except (RuntimeError, OSError, ValueError, IndexError, zipfile.BadZipFile) as exc:
                failures.append(f"{symbol} {month:%Y-%m}: {exc}")
                print(f"FAILED {failures[-1]}", flush=True)
    records.sort(key=lambda row: (row["symbol"], row["month"]))
    manifest = destination / "data-manifest.json"
    if not failures:
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != records:
                raise ValueError("Refusing to replace a different historical manifest")
        else:
            with manifest.open("x", encoding="utf-8") as out:
                out.write(json.dumps(records, indent=2) + "\n")
    print(f"Verified {len(records)}/{len(jobs)} daily archives, {sum(row['days'] for row in records)} UTC bars")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
