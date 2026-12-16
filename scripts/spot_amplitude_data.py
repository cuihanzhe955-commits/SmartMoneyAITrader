"""Sealed cohorts and checked, anonymous Binance Spot archives. No private endpoints."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import spot_shadow_data as ds
from scripts import spot_shadow_horizon_data as old
from scripts import spot_shadow_tail_data as archive

ROOT = Path("artifacts/dec14-amplitude-v2")
MODEL = ROOT / "model"
LOCK = "6f3fd937aeb9cbd8778efd75ddd0ac2357ba5fec31445cd961e72d20b0b46eea"
ASSETS = ("ADAUSDT", "AVAXUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "LINKUSDT", "SOLUSDT", "XRPUSDT")


def load_json(path):
    return json.loads(Path(path).read_bytes())


def protocol():
    path = MODEL / "protocol.json"
    ds.check(ds.digest(path) == LOCK, "protocol changed")
    p = load_json(path)
    prior = old.plan()
    ds.check(
        p["parent"] == old.LOCK
        and p["old"] == ds.digest(old.ROOT / "six/model.json")
        and p["inputs"] == ds.digest(old.ROOT / "inputs/receipt.json")
        and tuple(p["assets"]) == ASSETS
        and p["assets"] == prior["assets"]
        and p["train"] == prior["training"]
        and p["calibration"] == prior["development"]
        and p["excluded"] == prior["holdout"]
        and max(p["excluded"]) < min(p["reserve"])
        and max(p["train"]) < min(p["calibration"])
        and max(p["calibration"]) < min(p["excluded"]),
        "cohort overlap or different parent",
    )
    for stem, digest in p["dependencies"].items():
        ds.check(ds.digest(Path(__file__).with_name(stem + ".py")) == digest, "source changed " + stem)
    return p


def _fetch_one(url):
    name = url.split("/")[-1]
    folder = ROOT / "public"
    price, seal = folder / name, folder / (name + ".CHECKSUM")
    ds.check(not price.is_symlink() and not seal.is_symlink(), "archive symlink")
    raw = seal.read_bytes() if seal.is_file() else archive.public(url + ".CHECKSUM", 512)
    digest = archive.checksum(raw, name)
    content = price.read_bytes() if price.is_file() else archive.public(url, 8_000_000)
    ds.check(hashlib.sha256(content).hexdigest() == digest, "archive SHA256 mismatch")
    archive.retain(price, content)
    archive.retain(seal, raw)
    print(name, digest[:12], len(content), flush=True)
    return {"url": url, "sha256": digest, "bytes": len(content)}


def keys(p):
    return [archive.archive_url(sym, m) for m in p["reserve"] for sym in ASSETS]


def fetch():
    # Do not unzip, calculate labels or inspect market outcomes here.
    urls = keys(protocol())
    folder = ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(), "archive folder")
    folder.mkdir(exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0, len(urls), 2):
            records.extend(pool.map(_fetch_one, urls[i : i + 2]))
    archive.retain(ROOT / "archives.json", ds.encode(records))
    print("sealed archives", len(records), ds.digest(ROOT / "archives.json"), flush=True)


def reserve_prices(month, expected_manifest):
    p = protocol()
    manifest = ROOT / "archives.json"
    ds.check(month in p["reserve"] and ds.digest(manifest) == expected_manifest, "not in reserve")
    records = load_json(manifest)
    ds.check([row["url"] for row in records] == keys(p), "incomplete inventory")
    by_url = {row["url"]: row for row in records}
    columns = []
    for asset in ASSETS:
        url = archive.archive_url(asset, month)
        columns.append(archive.series(ROOT / "public" / url.split("/")[-1], by_url[url], month))
    return np.stack(columns, axis=1)


if __name__ == "__main__":
    fetch()
