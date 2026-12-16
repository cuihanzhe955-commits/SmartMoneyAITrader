"""Collect and verify hourly Binance public dated-basis replay archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from io import BytesIO, TextIOWrapper
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


HOST = "data.binance.vision"
ORIGIN = f"https://{HOST}/data"
HOUR = timedelta(hours=1)
MAX_ZIP_BYTES = 8_000_000
MAX_UNCOMPRESSED_BYTES = 16_000_000
CHECKSUM = re.compile(rb"([0-9a-fA-F]{64})\s+[ *]?([^\s]+)")


def download(url, limit):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "SMAT-public-archive-fetch/1.0"})
            with urlopen(request, timeout=20) as response:
                if response.status != 200 or urlsplit(response.geturl()).netloc != HOST or response.geturl() != url:
                    raise ValueError(f"Unexpected origin or status for {url}")
                data = response.read(limit + 1)
                if not data or len(data) > limit:
                    raise ValueError(f"Invalid response length for {url}")
                return data
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"HTTP {exc.code}: {url}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            if attempt == 2:
                raise RuntimeError(f"{url}: {exc}") from exc
        time.sleep(2 ** attempt)
    raise AssertionError("Unreachable download retry state")


def required_hours(expiry, plan):
    parsed = datetime.fromisoformat(expiry)
    if parsed.tzinfo is not None and parsed.utcoffset() != timedelta(0):
        raise ValueError("Expiry must use UTC")
    end = parsed.replace(tzinfo=UTC)
    first_open = end - timedelta(days=plan["eligibility_starts_days_before"], hours=24)
    last_open = end - timedelta(hours=plan["mandatory_flat_hours_before_expiry"]) - HOUR
    if first_open > last_open or first_open.minute or first_open.second or first_open.microsecond:
        raise ValueError(f"Invalid required hourly window: {expiry}")
    months = {}
    while first_open <= last_open:
        month = first_open.strftime("%Y-%m")
        months.setdefault(month, set()).add(int(first_open.timestamp()))
        first_open += HOUR
    return months


def archive_url(symbol, kind, expiry, month):
    ticker = f"{symbol}USDT"
    if kind == "spot":
        folder = "spot/monthly/klines"
    else:
        ticker += "_" + datetime.fromisoformat(expiry).strftime("%y%m%d")
        subfolder = "markPriceKlines" if kind == "mark" else "klines"
        folder = f"futures/um/monthly/{subfolder}"
    return f"{ORIGIN}/{folder}/{ticker}/1h/{ticker}-1h-{month}.zip"


def verify_hours(payload, required, filename):
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if (len(members) != 1 or members[0].filename != filename.removesuffix(".zip") + ".csv"
                or members[0].file_size > MAX_UNCOMPRESSED_BYTES):
            raise ValueError("Unexpected archive contents")
        with archive.open(members[0]) as stream:
            rows = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig"))
            observed = set()
            for index, row in enumerate(rows):
                if index == 0 and row[0] in ("open_time", "openTime"):
                    continue
                opened, closed = int(row[0]), int(row[6])
                scale = 1_000_000 if opened >= 100_000_000_000_000 else 1000
                if opened % (3600 * scale) or closed + 1 != opened + 3600 * scale:
                    raise ValueError(f"Invalid hour boundary: {opened}, {closed}")
                epoch = opened // scale
                if epoch in required:
                    if epoch in observed:
                        raise ValueError(f"Duplicated required hour: {epoch}")
                    observed.add(epoch)
            missing = required - observed
            if missing:
                first = datetime.fromtimestamp(min(missing), UTC).isoformat()
                raise ValueError(f"{len(missing)} required hours absent; first opening UTC {first}")


def write_new(path, payload):
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)


def acquire(destination, symbol, kind, expiry, month, hours):
    url = archive_url(symbol, kind, expiry, month)
    name = url.rsplit("/", 1)[-1]
    archive_path = destination / kind / name
    checksum_path = archive_path.with_suffix(".zip.CHECKSUM")
    checksum = checksum_path.read_bytes() if checksum_path.exists() else download(url + ".CHECKSUM", 1024)
    claim = CHECKSUM.fullmatch(checksum.strip())
    if claim is None or claim.group(2) != name.encode("ascii"):
        raise ValueError("Malformed publisher checksum or filename mismatch")
    payload = archive_path.read_bytes() if archive_path.exists() else download(url, MAX_ZIP_BYTES)
    sha256 = hashlib.sha256(payload).hexdigest()
    if sha256.encode("ascii") != claim.group(1).lower():
        raise ValueError("Archive SHA-256 does not match publisher checksum")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    write_new(archive_path, payload)
    write_new(checksum_path, checksum)
    verify_hours(payload, hours, name)
    return {"expiry": expiry, "symbol": symbol, "kind": kind, "month": month,
            "file": archive_path.relative_to(destination).as_posix(), "sha256": sha256, "url": url}


def collect(plan, destination):
    if not plan["evaluation_expiry_utc"] or not plan["assets"] or not set(plan["assets"]) <= {"BTC", "ETH"}:
        raise ValueError("Empty expiry list or unsupported asset set")
    windows = [(expiry, required_hours(expiry, plan)) for expiry in plan["evaluation_expiry_utc"]]
    requests = [
        (symbol, kind, expiry, month, hours)
        for expiry, months in windows
        for symbol in plan["assets"] for kind in ("spot", "perp", "mark")
        for month, hours in months.items()
    ]
    # Spot archives can be shared. Require one writer per path and check each
    # window against its own contiguous required hour set.
    url_groups = {}
    entries = []
    for request in requests:
        symbol, kind, expiry, month, hours = request
        url = archive_url(symbol, kind, expiry, month)
        entries.append((request, url))
        if url in url_groups:
            url_groups[url][-1].update(hours)
        else:
            url_groups[url] = (*request[:-1], set(hours))
    verified, failures = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(acquire, destination, *args): url for url, args in url_groups.items()}
        for work in as_completed(futures):
            url = futures[work]
            try:
                verified[url] = work.result()
            except (RuntimeError, OSError, ValueError, IndexError, zipfile.BadZipFile) as exc:
                failures[url] = str(exc)
    # Preserve every verified locator even when the collector detects gaps.
    records = [
        {**verified[url], "expiry": request[2]}
        for request, url in entries if url in verified
    ]
    return records, failures, len(url_groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    manifest = args.destination / "data-manifest.json"
    if manifest.exists():
        parser.error(f"Manifest already exists: {manifest}")
    records, failures, requested = collect(plan, args.destination)
    args.destination.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2)
        stream.write("\n")
    print(f"Verified {requested - len(failures)}/{requested} unique archives; {len(records)} manifest rows")
    for url, failure in sorted(failures.items()):
        print(f"FAILED {url}: {failure}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
