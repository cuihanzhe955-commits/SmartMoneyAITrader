"""Sealed inputs for a single spot simulation. No exchange/account API paths."""

from __future__ import annotations

import hashlib
from pathlib import Path

from scripts import spot_netprofit_data as d
from scripts import spot_regime_archives as archive
from scripts import spot_shadow_data as ds

ROOT = Path("artifacts/dec14-flow-v1")
OLD = Path("artifacts/dec14-consensus-v1")
LOCK = "df8d66d3077c10cebd57d1bc5c6200df18d9cbbae2c220faf777427576cdc7d9"
RATES = ("BTCUSDT", "ETHUSDT")
check = ds.check
read = d.d.load_json


def plan():
    f = ROOT / "protocol.json"
    check(ds.digest(f) == LOCK, "unrecognized design")
    p = read(f)
    for name, item in [
        ("before", ROOT / "before.json"),
        ("diagnosis", ROOT / "diagnosis.json"),
        ("inventory", OLD / "inventory.json"),
        ("prior_grid", OLD / "inputs/receipt.json"),
        ("control", archive.ROOT / "models/model.json"),
    ]:
        check(ds.digest(item) == p[name], "changed baseline " + name)
    check(set(p["secondary"]).isdisjoint(read(OLD / "inputs/receipt.json")["holdout"]), "previously scored")
    return p


def funding(s, m):
    return f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"


def sources(p):
    dates = p["fit"] + p["calibration"] + p["secondary"] + p["primary"]
    return [funding(s, m) for m in dates for s in RATES] + [
        d.archive.archive_url(s, m) for m in p["primary"] for s in p["assets"]
    ]


def local(u):
    return (
        (OLD if u.startswith(d.archive.BASE) and not u.endswith("-2024-08.zip") else ROOT)
        / "public"
        / u.rsplit("/", 1)[1]
    )


def verify(f, rec):
    s = f.with_suffix(".zip.CHECKSUM")
    check(
        not f.is_symlink()
        and not s.is_symlink()
        and not f.parent.is_symlink()
        and f.stat().st_size == rec["bytes"]
        and ds.digest(f) == rec["sha256"] == d.archive.checksum(s.read_bytes(), f.name),
        "archive changed " + f.name,
    )


def inventory(p):
    fresh = read(ROOT / "datasets/archives.json")
    check(fresh["protocol"] == LOCK and [i["url"] for i in fresh["files"]] == sources(p), "source mismatch")
    all_rows = read(OLD / "inventory.json") + fresh["files"]
    ids = {r["url"]: r for r in all_rows}
    check(len(all_rows) == len(ids) == 158, "duplicate files")
    return ids


def fetch():
    p = plan()
    urls = sources(p)
    check(
        len(set(urls)) == 38 and all(u.startswith("https://data.binance.vision/data/") for u in urls),
        "unexpected download",
    )
    reader = d.Public({"fit": [], "primary": [], "recent_days": []})
    reader.allow = set(urls) | {u + ".CHECKSUM" for u in urls}
    entries = []
    try:
        for u in urls:
            d.yield_for_desk()
            f = local(u)
            s = f.with_suffix(".zip.CHECKSUM")
            check(
                f.parent.resolve() == ROOT.resolve() / "public" and not f.is_symlink() and not s.is_symlink(),
                "folder",
            )
            raw = s.read_bytes() if s.exists() else reader.read(u + ".CHECKSUM", 512)
            digest = d.archive.checksum(raw, f.name)
            d.archive.retain(s, raw)
            blob = f.read_bytes() if f.exists() else reader.read(u, 8000000 if "/spot/" in u else 65536)
            check(hashlib.sha256(blob).hexdigest() == digest, "bad public archive")
            d.archive.retain(f, blob)
            rec = {"url": u, "bytes": len(blob), "sha256": digest}
            verify(f, rec)
            entries.append(rec)
            print("verified", len(entries), f.name, len(blob), flush=True)
    finally:
        reader.close()
    ds.save(
        ROOT / "datasets/archives.json",
        {"protocol": LOCK, "files": entries, "bytes": sum(x["bytes"] for x in entries), "at": ds.ms()},
    )
    inventory(p)


if __name__ == "__main__":
    archive.retry_fetch(fetch)
