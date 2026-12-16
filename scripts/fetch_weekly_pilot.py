"""Collect closed UTC daily spot archives with immutable receipt timestamps."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from scripts.fetch_dated_basis_archives import MAX_ZIP_BYTES, download
from scripts.research_weekly_spot import DATA, sha, verified_bars


SYMBOLS = ("BTCUSDT", "ETHUSDT")
PILOT_START = date(2026, 12, 14)
WARMUP_FIRST = PILOT_START - timedelta(days=87)
WARMUP_LAST = date(2026, 12, 11)
DEFAULT_DESTINATION = Path("artifacts/dec12-weekly-spot/forward/market")


def publish(path, payload):
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"Published archive content differs: {path.name}")


def check_receipt(archive, receipt_path, url, symbol, day):
    receipt = json.loads(receipt_path.read_bytes())
    if set(receipt) != {"url", "sha256", "received_utc"} or receipt["url"] != url:
        raise ValueError(f"Invalid receipt identity: {archive.name}")
    timestamp = datetime.fromisoformat(receipt["received_utc"])
    if timestamp.utcoffset() != timedelta(0) or not day < timestamp.date():
        raise ValueError(f"Receipt precedes the completed UTC candle: {archive.name}")
    if timestamp > datetime.now(UTC):
        raise ValueError(f"Receipt time is in the future: {archive.name}")
    verified_bars(archive, symbol, day.isoformat(), receipt["sha256"])


def acquire(destination, symbol, day):
    period = day.isoformat()
    archive = destination / f"{symbol}-1d-{period}.zip"
    checksum_path = archive.with_suffix(".zip.CHECKSUM")
    receipt_path = archive.with_suffix(".zip.receipt.json")
    url = f"{DATA}/daily/klines/{symbol}/1d/{archive.name}"
    if receipt_path.exists():
        check_receipt(archive, receipt_path, url, symbol, day)
        return archive

    # Re-download even when recovering unreceipted files. Only a fresh verified
    # retrieval can establish a receipt when the original timestamp is unknown.
    checksum = download(url + ".CHECKSUM", 1024)
    payload = download(url, MAX_ZIP_BYTES)
    digest = sha(payload)
    with TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary) / archive.name
        staged.write_bytes(payload)
        staged.with_suffix(".zip.CHECKSUM").write_bytes(checksum)
        verified_bars(staged, symbol, period, digest)
    received = datetime.now(UTC).isoformat()
    publish(archive, payload)
    publish(checksum_path, checksum)
    try:
        with receipt_path.open("x", encoding="utf-8") as stream:
            json.dump({"url": url, "received_utc": received, "sha256": digest}, stream)
            stream.write("\n")
    except FileExistsError:
        check_receipt(archive, receipt_path, url, symbol, day)
    return archive


def fetch(destination: Path, symbols: list, first: date, last: date):
    """Return verified archive paths for inclusive UTC candle opening dates."""
    if first > last or last >= datetime.now(UTC).date():
        raise ValueError("Request only completed UTC candles in chronological order")
    if not symbols or len(set(symbols)) != len(symbols) or not set(symbols) <= set(SYMBOLS):
        raise ValueError("Use distinct pilot symbols BTCUSDT and ETHUSDT")
    destination.mkdir(parents=True, exist_ok=True)
    dates = [first + timedelta(days=offset) for offset in range((last - first).days + 1)]
    files, failures = [], []
    with ThreadPoolExecutor(max_workers=10) as pool:
        cases = {pool.submit(acquire, destination, symbol, day): (symbol, day)
                 for day in dates for symbol in symbols}
        for future in as_completed(cases):
            symbol, day = cases[future]
            try:
                files.append(future.result())
            except (BadZipFile, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                failures.append(f"{symbol} {day}: {exc}")
    if failures:
        raise RuntimeError(f"Verified {len(files)}/{len(cases)} pilot archives. "
                           + "\n".join(sorted(failures)))
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description="Fetch the frozen pilot prewarm archive range.")
    parser.add_argument("destination", type=Path, nargs="?", default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    try:
        files = fetch(args.destination, list(SYMBOLS), WARMUP_FIRST, WARMUP_LAST)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {len(files)} pilot daily archives and receipts for "
          f"{WARMUP_FIRST.isoformat()} through {WARMUP_LAST.isoformat()} inclusive.")


if __name__ == "__main__":
    main()
