"""Locked Binance historical files only. Fetching and training are separate commands."""

from __future__ import annotations

from pathlib import Path

from scripts import spot_flow_archives as a
from scripts import spot_model_store as store
from scripts import spot_netprofit_data as data

ROOT = Path("artifacts/dec14-edge-v1")
LOCK = "fd57b1718c311a8bb0b2eb809bd508bc8f91f0b1d810e6ce436f8a9b38d93351"
require = store.require


def plan():
    path = store.safe_path(ROOT / "protocol.json")
    require(store.digest(path) == LOCK, "unrecognized protocol")
    p = a.read(path)
    base = a.plan()
    require(
        p["fit"] == base["fit"]
        and p["calibration"] == base["calibration"]
        and p["costs"] == base["costs"]
        and p["seeds"] == base["seeds"]
        and p["source"] == a.LOCK
        and not any(p["permissions"].values()),
        "baseline mismatch",
    )
    require(
        [p["assets"][i] for i in (2, 4)] == list(a.RATES)
        and set(p["targets"]).isdisjoint(base["assets"])
        and all(m > max(p["calibration"]) for m in p["holdout"]),
        "contaminated split",
    )
    return p


def sources(p):
    remote = [data.archive.archive_url(s, m) for m in p["holdout"] for s in p["targets"]]
    remote += [a.funding(s, m) for m in p["holdout"] for s in a.RATES]
    existing = [data.archive.archive_url(s, m) for m in p["context_warmup"] + p["holdout"] for s in a.RATES]
    require(
        len(set(remote + existing)) == 32
        and all(u.startswith("https://data.binance.vision/data/") for u in remote + existing),
        "unexpected file list",
    )
    return remote, existing


def file_for(url):
    folder = (
        data.ROOT
        if url.startswith(data.archive.BASE) and url.split("/")[-1].split("-")[0] in a.RATES
        else ROOT
    )
    f = folder / "public" / url.rsplit("/", 1)[1]
    store.safe_path(f)
    store.safe_path(f.with_suffix(".zip.CHECKSUM"))
    return f


def verified():
    p = plan()
    remote, existing = sources(p)
    r = a.read(ROOT / "archives.json")
    require(
        r["protocol"] == LOCK and [row["url"] for row in r["files"]] == remote + existing,
        "archive set changed",
    )
    for row in r["files"]:
        a.verify(file_for(row["url"]), row)
    return r


def fetch():
    p = plan()
    remote, existing = sources(p)
    reader = data.Public({"fit": [], "primary": [], "recent_days": []})
    reader.allow = set(remote) | {u + ".CHECKSUM" for u in remote}
    items = []
    try:
        for url in remote + existing:
            data.yield_for_desk()
            f = file_for(url)
            s = f.with_suffix(".zip.CHECKSUM")
            if url in existing:
                require(f.is_file() and s.is_file(), "local context absent")
            else:
                if not s.exists():
                    raw = reader.read(url + ".CHECKSUM", 512)
                    data.archive.checksum(raw, f.name)
                    store.publish_file(s, data=raw)
                if not f.exists():
                    h = data.archive.checksum(s.read_bytes(), f.name)
                    payload = reader.read(url, 8_000_000 if "/spot/" in url else 65536)
                    store.publish_file(f, data=payload, expected=h)
            row = {"url": url, "bytes": f.stat().st_size, "sha256": store.digest(f)}
            a.verify(f, row)
            items.append(row)
            print(len(items), f.name, row["bytes"], flush=True)
    finally:
        reader.close()
    receipt = {
        "protocol": LOCK,
        "files": items,
        "public_bytes": sum(i["bytes"] for i in items if i["url"] in remote),
    }
    store.publish_file(ROOT / "archives.json", data=store.encode(receipt))
    verified()


if __name__ == "__main__":
    a.archive.retry_fetch(fetch)
