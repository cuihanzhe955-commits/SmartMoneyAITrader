"""Frozen public candles and lineage. No private exchange transport or system setting changes."""

from __future__ import annotations

import calendar
import hashlib
import http.client
import ssl
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_amplitude_data as d
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_horizon_data as hd
from scripts import spot_shadow_tail_data as archive

ROOT = Path("artifacts/dec14-netprofit-v1")
LOCK = "3230775e75fd492f69cee7023794bc616fd7a019e2e3c9ea299db4bf869eb6d5"
ASSETS = d.ASSETS
DAYBASE = "https://data.binance.vision/data/spot/daily/klines/"
check = ds.check


def plan():
    path = ROOT / "protocol.json"
    check(ds.digest(path) == LOCK, "plan hash mismatch")
    p = d.load_json(path)
    check(
        p["lineage"] == ds.digest(ROOT / "before.json")
        and tuple(p["assets"]) == ASSETS
        and p["reference_parent"] == hd.LOCK
        and p["old_exact"] == ds.digest(hd.ROOT / "six/model.json")
        and p["amplitude"] == ds.digest(d.MODEL / "repeat-nine/model.json")
        and p["inputs"] == ds.digest(hd.ROOT / "inputs/receipt.json")
        and p["recent_fit"] == hd.plan()["training"]
        and max(p["fit"]) < min(p["primary"])
        and max(p["recent_fit"]) < min(p["recent_days"])
        and len(p["seeds"]) == 9,
        "lineage",
    )
    return p


def quiet_seconds(now):
    """Pause before an existing pilot's decision/settlement. No action on that pilot."""
    # Dec 14 at 10, 12, 14, 16 and 20 UTC, and Dec 15 at 00, 04 and 08 UTC.
    start = datetime(2026, 12, 14, tzinfo=UTC).timestamp()
    for hour in (10, 12, 14, 16, 20, 24, 28, 32):
        anchor = start + 3600 * hour
        if anchor - 120 <= now < anchor + 180:
            return anchor + 180 - now
    return 0.0


def yield_for_desk():
    delay = quiet_seconds(time.time())
    if delay > 0:
        print("desk priority", round(delay, 1), flush=True)
        time.sleep(delay)


def source_urls(p, daily=False):
    if daily:
        return [f"{DAYBASE}{s}/1m/{s}-1m-{day}.zip" for day in p["recent_days"] for s in ASSETS]
    return [archive.archive_url(sym, m) for m in p["fit"] + p["primary"] for sym in ASSETS]


class Refusal(ValueError):
    """No retry of a 4xx/redirect or a changed protocol."""


class Public:
    def __init__(self, p):
        self.connection = None
        bases = source_urls(p) + source_urls(p, True)
        self.allow = set(bases) | {u + ".CHECKSUM" for u in bases}
        self.requests = 0

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def read(self, url, limit):
        check(url in self.allow and 0 < limit <= 8_000_000, "undeclared public file")
        for attempt in range(6):
            if quiet_seconds(time.time()):
                self.close()
                yield_for_desk()
            self.requests += 1
            try:
                if self.connection is None:
                    self.connection = http.client.HTTPSConnection("data.binance.vision", timeout=10)
                self.connection.request("GET", url.removeprefix("https://data.binance.vision"))
                with self.connection.getresponse() as r:
                    if r.status != 200:
                        raise Refusal(f"public archive HTTP {r.status}")
                    content = r.read(limit + 1)
                    if r.length not in (None, 0):
                        raise http.client.IncompleteRead(b"")
                    check(0 < len(content) <= limit, "archive size")
                    return content
            except ssl.SSLCertVerificationError:
                raise
            except (OSError, http.client.IncompleteRead) as exc:
                self.close()
                print("interruption", url.split("/")[-1], type(exc).__name__, attempt + 1, flush=True)
                if attempt == 5:
                    raise
                time.sleep(1 + attempt)


def public_months(p, reader, folder):
    check(not folder.is_symlink(), "untrusted folder")
    folder.mkdir(exist_ok=True)
    entries = []
    for url in source_urls(p):
        name = url.split("/")[-1]
        f = folder / name
        seal = folder / (name + ".CHECKSUM")
        check(not f.is_symlink() and not seal.is_symlink(), "archive link")
        raw = seal.read_bytes() if seal.exists() else reader.read(url + ".CHECKSUM", 512)
        digest = archive.checksum(raw, name)
        archive.retain(seal, raw)
        blob = f.read_bytes() if f.exists() else reader.read(url, 8_000_000)
        check(hashlib.sha256(blob).hexdigest() == digest, "price digest")
        archive.retain(f, blob)
        entries.append({"url": url, "sha256": digest, "bytes": len(blob)})
        print("public", len(entries), name, digest[:10], flush=True)
    return entries


def fetch():
    p = plan()
    reader = Public(p)
    try:
        records = public_months(p, reader, ROOT / "public")
        archive.retain(ROOT / "monthly.json", ds.encode(records))
        print("monthly inventory", ds.digest(ROOT / "monthly.json"), flush=True)
    finally:
        reader.close()


def months(p, manifest, name, role):
    check(role in ("fit", "primary") and name in p[role], "wrong cohort")
    path = ROOT / "monthly.json"
    check(ds.digest(path) == manifest, "monthly manifest changed")
    inventory = d.load_json(path)
    check([q["url"] for q in inventory] == source_urls(p), "market inventory")
    records = {x["url"]: x for x in inventory}
    closes = []
    yield_for_desk()
    for sym in ASSETS:
        url = archive.archive_url(sym, name)
        key = url.split("/")[-1]
        seal = ROOT / "public" / (key + ".CHECKSUM")
        check(
            not seal.is_symlink() and archive.checksum(seal.read_bytes(), key) == records[url]["sha256"],
            "monthly seal",
        )
        closes.append(archive.series(ROOT / "public" / key, records[url], name))
    y, m = map(int, name.split("-"))
    result = np.column_stack(closes)
    check(result.shape == (calendar.monthrange(y, m)[1] * 1440, len(ASSETS)), "bar coverage")
    return result


def build_fit(p, manifest):
    dest = ROOT / "early-inputs"
    dest.mkdir(exist_ok=True)
    entries = {}
    for month in p["fit"]:
        v = months(p, manifest, month, "fit")
        r = hd.panel(v, p["assets"], True)
        src = np.column_stack([r["x"], r["scale"], r["target"], r["drop"]]).astype(np.float32)
        target = dest / (month + ".npy")
        check(not target.is_symlink(), "feature symlink")
        if target.exists():
            check(np.array_equal(np.load(target, allow_pickle=False), src), "existing training inputs differ")
        else:
            with target.open("xb") as f:
                np.save(f, src, allow_pickle=False)
        entries[month] = {"n": len(src), "sha256": ds.digest(target)}
        print("training archive", month, len(src), flush=True)
    receipt = {"protocol": LOCK, "months": entries, "inventory": manifest, "builder": ds.digest(__file__)}
    archive.retain(dest / "receipt.json", ds.encode(receipt))
    return dest, receipt


def later_fit(p):
    folder = hd.ROOT / "inputs"
    check(ds.digest(folder / "receipt.json") == p["inputs"], "late input hash")
    receipt = d.load_json(folder / "receipt.json")
    check(
        set(receipt["months"]) == set(p["recent_fit"]) and receipt["builder"] == ds.digest(hd.__file__),
        "late period",
    )
    for m, q in receipt["months"].items():
        check(ds.digest(folder / (m + ".npy")) == q["sha256"], "altered later input")
    return folder, receipt


if __name__ == "__main__":
    fetch()
