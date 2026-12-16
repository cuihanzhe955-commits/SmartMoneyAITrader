"""One new archival vintage. Only the explicitly invoked fetch stage has a network reader."""

from __future__ import annotations

import hashlib
import http.client
import os
import socket
import ssl
import sys
import time
from pathlib import Path

from scripts import spot_consensus_data as old
from scripts import spot_netprofit_data as d
from scripts import spot_shadow_data as ds

ROOT = Path("artifacts/dec14-regime-v1")
LOCK = "9e216a0290fd4c56d7237ab0494c5ad62f8f6c75c1bdd93b7b378205a4c9900d"
check = ds.check


def plan():
    path = ROOT / "protocol.json"
    check(ds.digest(path) == LOCK, "wrong regime plan")
    p = d.d.load_json(path)
    dates = p["pretrain"] + p["fit"] + p["calibration"] + p["primary"]
    parent = old.plan()
    check(
        dates == sorted(set(dates)) == p["hours"]
        and len(dates) == 48
        and tuple(p["assets"]) == d.ASSETS
        and p["lineage"] == ds.digest(ROOT / "before.json")
        and p["reference"] == ds.digest(old.ROOT / "holdout/result.json")
        and p["parent"] == old.LOCK
        and max(p["primary"]) < min(parent["fit"])
        and all(p[k] == parent[k] for k in ("costs", "legacy", "previous", "enhanced", "optimizer")),
        "lineage or time split changed",
    )
    return p


def url(symbol, interval, month):
    check(interval in ("1h", "1m"), "resolution")
    return (
        d.archive.archive_url(symbol, month)
        .replace("/1m/", "/" + interval + "/")
        .replace("-1m-", "-" + interval + "-")
    )


def sources(p):
    return [url(s, "1h", month) for month in p["hours"] for s in p["market"]] + [
        url(s, "1m", month) for month in p["fit"] + p["calibration"] + p["primary"] for s in p["assets"]
    ]


def fetch():
    p = plan()
    urls = sources(p)
    check(
        len(set(urls)) == len(urls) == 216 and all(u.startswith(d.archive.BASE) for u in urls),
        "source allowlist",
    )
    folder = ROOT / "public"
    check(
        folder.is_dir() and not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(),
        "unsafe folder",
    )
    reader = d.Public({"fit": [], "primary": [], "recent_days": []})
    reader.allow = set(urls) | {u + ".CHECKSUM" for u in urls}
    entries = []
    try:
        for u in urls:
            name = u.rsplit("/", 1)[-1]
            f = folder / name
            seal = folder / (name + ".CHECKSUM")
            check(not f.is_symlink() and not seal.is_symlink(), "unsafe archive path")
            raw = seal.read_bytes() if seal.exists() else reader.read(u + ".CHECKSUM", 512)
            digest = d.archive.checksum(raw, name)
            d.archive.retain(seal, raw)
            blob = f.read_bytes() if f.exists() else reader.read(u, 8_000_000)
            check(hashlib.sha256(blob).hexdigest() == digest, "market data hash")
            d.archive.retain(f, blob)
            entries.append({"url": u, "bytes": len(blob), "sha256": digest})
            if len(entries) % 24 == 0 or len(entries) > 207:
                print("verified", len(entries), name, digest[:10], flush=True)
        d.archive.retain(ROOT / "inventory.json", ds.encode(entries))
        print("inventory", ds.digest(ROOT / "inventory.json"), flush=True)
    finally:
        reader.close()


def retry_fetch(action=fetch, pause=time.sleep, attempts=12):
    """Resume byte-verified inputs on transport interruptions only. No new sources or network settings."""
    check(1 <= attempts <= 12, "retry budget")
    for n in range(attempts):
        try:
            return action()
        except (ssl.SSLCertVerificationError, PermissionError, FileNotFoundError):
            raise
        except (TimeoutError, ConnectionError, socket.gaierror, ssl.SSLEOFError, http.client.IncompleteRead) as exc:
            if n + 1 == attempts:
                raise
            seconds = min(300, 30 * (2**n))
            print("retry", ds.ms(), n + 1, type(exc).__name__, seconds, flush=True)
            pause(seconds)


def acquire():
    # Single-use launcher in its own process. The training and scoring process denies socket connections.
    token = ROOT / "acquire.json"
    check(not (ROOT / "downloaded.json").exists(), "already downloaded")
    ds.save(token, {"at": ds.ms(), "pid": os.getpid(), "protocol": LOCK})
    try:
        retry_fetch()
        record = {"at": ds.ms(), "manifest": ds.digest(ROOT / "inventory.json"), "protocol": LOCK, "ok": True}
    except BaseException as exc:
        ds.save(ROOT / "download-blocked.json", {"at": ds.ms(), "ok": False, "error": type(exc).__name__})
        raise
    ds.save(ROOT / "downloaded.json", record)


if __name__ == "__main__":
    check(sys.argv[1:] in ([], ["--resume"]), "unsupported command")
    (acquire if sys.argv[1:] else fetch)()
