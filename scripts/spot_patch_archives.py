"""One locked archival panel. No credentials, quotes or exchange client."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from scripts import spot_edge_archives as original
from scripts import spot_edge_data as market
from scripts import spot_flow_archives as fa
from scripts import spot_model_store as store
from scripts import spot_netprofit_data as ds

ROOT = Path("artifacts/dec14-patch-v1")
LOCK = "4a64a3692f4a18b85aea9374e49eee904fef27702b11db6edb915d881026cc4b"
check = store.require


def plan():
    f = store.safe_path(ROOT / "protocol-v2.json")
    check(store.digest(f) == LOCK, "unrecognized training plan")
    p = fa.read(f)
    check(
        p["targets"] == [v for v in p["assets"] if v not in fa.RATES] and len(p["targets"]) == 6,
        "wrong symbols",
    )
    check(
        max(p["fit"]) < min(p["calibration"]) <= max(p["calibration"]) < min(p["holdout"])
        and set(p["targets"]).isdisjoint(p["train_assets"])
        and not any(p["permissions"].values()),
        "split violation",
    )
    for names in (p["assets"], p["train_assets"]):
        check(
            len(set(names)) == 8 and [names[i] for i in (2, 4)] == list(fa.RATES), "unknown reference slots"
        )
    return p


def remote_files(p):
    remote, _ = original.sources(p)
    return remote


def path(url):
    return ROOT / "public" / url.rsplit("/", 1)[1]


def verified():
    p = plan()
    rows = fa.read(ROOT / "archives.json")
    check(
        rows["protocol"] == LOCK and [r["url"] for r in rows["files"]] == remote_files(p), "unexpected data"
    )
    for r in rows["files"]:
        fa.verify(path(r["url"]), r)
    return {r["url"]: r for r in rows["files"]}


def fetch():
    urls = remote_files(plan())
    api = ds.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = set(urls) | {u + ".CHECKSUM" for u in urls}
    rows = []
    try:
        for url in urls:
            ds.yield_for_desk()
            f = store.safe_path(path(url))
            c = store.safe_path(f.with_suffix(".zip.CHECKSUM"))
            if not c.exists():
                raw = api.read(url + ".CHECKSUM", 512)
                ds.archive.checksum(raw, f.name)
                store.publish_file(c, data=raw)
            h = ds.archive.checksum(c.read_bytes(), f.name)
            if not f.exists():
                store.publish_file(f, data=api.read(url, 8_000_000 if "/spot/" in url else 65536), expected=h)
            row = {"url": url, "sha256": h, "bytes": f.stat().st_size}
            fa.verify(f, row)
            rows.append(row)
            print("verified", len(rows), f.name, row["bytes"], flush=True)
    finally:
        api.close()
    store.publish_file(ROOT / "archives.json", data=store.encode({"protocol": LOCK, "files": rows}))
    verified()


def read(p, s, m, external=None, *, rate=False):
    if external is None:
        check(
            not rate
            and (
                (m in p["fit"] + p["calibration"] and s in p["train_assets"])
                or (m in p["context_warmup"] + p["holdout"] and s in fa.RATES)
            ),
            "undeclared input",
        )
        filename = f"{s}-1m-{m}.zip"
        match = [(k, v) for k, v in p["inputs"].items() if Path(k).name == filename]
        check(len(match) == 1, "missing registered input")
        f = store.safe_path(match[0][0])
        check(store.digest(f) == match[0][1], "historical file changed")
    else:
        check(m in p["holdout"] and s in (fa.RATES if rate else p["targets"]), "invalid evaluation file")
        u = fa.funding(s, m) if rate else ds.archive.archive_url(s, m)
        f = store.safe_path(path(u))
        fa.verify(f, external[u])
    with zipfile.ZipFile(f) as z:
        items = z.infolist()
        check(
            len(items) == 1 and items[0].filename == f.stem + ".csv" and items[0].file_size <= 18_000_000,
            "unexpected archive",
        )
        with z.open(items[0]) as src:
            if rate:
                check(
                    src.readline().strip() == b"calc_time,funding_interval_hours,last_funding_rate",
                    "unregistered funding rate format",
                )
            rows = np.loadtxt(src, delimiter=",", comments=None)
    if rate:
        return market.funding(rows, m)
    bars, tape = market.candle(rows, m)
    if m == "2024-08":
        bars[:7200] = np.nan
        tape[:7200] = np.nan
    return bars, tape


if __name__ == "__main__":
    fa.archive.retry_fetch(fetch)
