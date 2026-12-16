"""Optional, strictly public monthly spot archive download & checked close-price loader.

No trading endpoints, API key or browser context. The model imports the reader only.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import re
import time
import zipfile
from datetime import datetime, timezone
from urllib import request
from urllib.error import HTTPError, URLError

import numpy as np

from scripts import spot_shadow_data as ds

ROOT = ds.ROOT / "tail"
BASE = "https://data.binance.vision/data/spot/monthly/klines/"
LOCK = "f69674a8ca363129fc97af5f0921f964e1f39206342c94ecf4b0367b551618cf"
INDEX = "3920789a8a245ba3bde9c4ba57228a84db2cbd7e0301836fc588398a5b36dc6e"
TEST_MANIFEST = "32bbfe20b7af49955418f250cf80af77cc5566bfe4d8b8d250861ca8d59fb67e"


def plan():
    commitments = ROOT / "blind.json", ROOT / "index-clarification.json"
    ds.check(tuple(map(ds.digest, commitments)) == (LOCK, INDEX), "changed risk experiment")
    spec, correction = (json.loads(f.read_bytes()) for f in commitments)
    ds.check(
        spec["upstream"] == ds.digest(ds.ROOT / "plan.json")
        and correction["parent"] == LOCK
        and spec["locked_at_ms"] < correction["at_ms"]
        and spec["train"] + spec["cal"] + spec["blind"]
        == sorted(set(spec["train"] + spec["cal"] + spec["blind"])),
        "wrong risk chronology",
    )
    return spec


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("public archives cannot redirect")


def archive_url(sym, month):
    ds.check(
        bool(re.fullmatch("[A-Z]{2,10}USDT", sym))
        and bool(re.fullmatch("20[0-9]{2}-(0[1-9]|1[0-2])", month)),
        "invalid monthly key",
    )
    return f"{BASE}{sym}/1m/{sym}-1m-{month}.zip"


def public(url, limit):
    ds.check(url.startswith(BASE), "archive origin")
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    for attempt in range(3):
        try:
            with opener.open(url, timeout=18) as resp:
                ds.check(resp.status == 200 and resp.geturl() == url, "untrusted public response")
                blob = resp.read(limit + 1)
                ds.check(0 < len(blob) <= limit, "archive download size")
                return blob
        except HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)


def checksum(raw, filename):
    fields = raw.decode("ascii").strip().split()
    ds.check(
        len(fields) == 2
        and fields[1] in {filename, "*" + filename}
        and bool(re.fullmatch("[0-9a-f]{64}", fields[0])),
        "checksum file mismatch",
    )
    return fields[0]


def retain(path, content):
    ds.check(not path.is_symlink(), "symlink")
    if path.exists():
        ds.check(path.is_file() and path.read_bytes() == content, "existing file differs")
    else:
        with path.open("xb") as fd:
            fd.write(content)


def fetch():
    spec = plan()
    folder = ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(), "archive directory")
    folder.mkdir(exist_ok=True)
    entries = []
    for month in spec["blind"]:
        for sym in spec["assets"]:
            url = archive_url(sym, month)
            name = url.split("/")[-1]
            file = folder / name
            seal = folder / (name + ".CHECKSUM")
            ds.check(not file.is_symlink() and not seal.is_symlink(), "redirected archive")
            raw = seal.read_bytes() if seal.exists() else public(url + ".CHECKSUM", 512)
            expected = checksum(raw, name)
            data = file.read_bytes() if file.exists() else public(url, 8_000_000)
            ds.check(hashlib.sha256(data).hexdigest() == expected, "official archive digest")
            retain(file, data)
            retain(seal, raw)
            entries.append(dict(url=url, bytes=len(data), sha256=expected))
            print(name, expected[:12], len(data), flush=True)
    ds.check(hashlib.sha256(ds.encode(entries)).hexdigest() == TEST_MANIFEST, "data vendor revision")
    retain(ROOT / "archives.json", ds.encode(entries))


def validate_rows(rows, month):
    year, mon = map(int, month.split("-"))
    n = calendar.monthrange(year, mon)[1] * 1440
    # Binance spot archives switched from ms to us on 1 January 2025.
    factors = 1_000_000 if month >= "2025-01" else 1_000
    start = int(datetime(year, mon, 1, tzinfo=timezone.utc).timestamp()) * factors
    length = 60 * factors
    ds.check(rows.shape == (n, 12) and np.isfinite(rows).all(), "missing minute or non-finite value")
    ds.check(
        np.array_equal(rows[:, 0], start + np.arange(n, dtype=np.int64) * length)
        and np.array_equal(rows[:, 6], rows[:, 0] + length - 1),
        "open/close clock or duplicate",
    )
    ds.check(
        (rows[:, 3] > 0).all()
        and (rows[:, 3] <= np.minimum(rows[:, 1], rows[:, 4])).all()
        and (rows[:, 2] >= np.maximum(rows[:, 1], rows[:, 4])).all()
        and (rows[:, [5, 7, 8, 9, 10]] >= 0).all(),
        "invalid price/volume",
    )
    return rows[:, 4].copy()


def series(path, entry, month):
    ds.check(
        not path.is_symlink()
        and path.stat().st_size == entry["bytes"]
        and ds.digest(path) == entry["sha256"],
        "unverified risk data",
    )
    if month >= "2025-01":
        seal = path.with_suffix(".zip.CHECKSUM")
        ds.check(
            not seal.is_symlink() and checksum(seal.read_bytes(), path.name) == entry["sha256"],
            "checksum changed",
        )
    with zipfile.ZipFile(path) as zf:
        info = zf.infolist()
        ds.check(
            len(info) == 1 and info[0].filename == path.stem + ".csv" and info[0].file_size <= 18_000_000,
            "unexpected ZIP contents",
        )
        with zf.open(info[0]) as f:
            values = np.loadtxt(f, delimiter=",", comments=None, dtype=np.float64)
    return validate_rows(values, month)


def panel(month, spec):
    if month in spec["blind"]:
        folder = ROOT / "public"
        manifest = ROOT / "archives.json"
        ds.check(ds.digest(manifest) == TEST_MANIFEST, "changed holdout list")
    else:
        ds.check(month in spec["train"] + spec["cal"], "unexpected risk period")
        folder = ds.ARCHIVES
        manifest = folder / "data-manifest.json"
        ds.check(ds.digest(manifest) == ds.plan()["minute_hash"], "changed development list")
    entries = {r["url"]: r for r in json.loads(manifest.read_bytes())}
    out = []
    for sym in spec["assets"]:
        url = archive_url(sym, month)
        ds.check(url in entries, "incomplete price panel")
        out.append(series(folder / url.split("/")[-1], entries[url], month))
    return np.stack(out, axis=1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--archives-only", action="store_true", required=True)
    parser.parse_args()
    fetch()
