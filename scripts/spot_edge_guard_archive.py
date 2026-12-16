"""Following quarter only. Reuse local BTC/ETH archives without altering either prior project."""

from __future__ import annotations

from pathlib import Path

from scripts import spot_edge_archives as first
from scripts import spot_flow_archives as fa
from scripts import spot_model_store as store
from scripts import spot_netprofit_data as data

ROOT = Path("artifacts/dec14-edge-guard-v1")
LOCK = "757f62104f757307dd4e6511a6808de255ed8de18a05c9090c26e2321d50747c"
check = store.require


def plan():
    path = ROOT / "protocol.json"
    check(store.digest(path) == LOCK, "changed follow-up design")
    p = fa.read(path)
    previous = first.plan()
    check(
        p["protocol"] == first.LOCK
        and p["weights"] == store.digest(first.ROOT / "models/model.json")
        and p["review"] == store.digest(first.ROOT / "holdout/result.json")
        and p["gate"] == previous["acceptance"]
        and p["context_warmup"] == [previous["holdout"][-1]]
        and min(p["holdout"]) > max(previous["holdout"])
        and all(p[k] == previous[k] for k in ("costs", "assets", "targets", "permissions")),
        "unexpected overlap or drift",
    )
    return p


def path_for(u):
    filename = u.rsplit("/", 1)[1]
    if u.startswith(data.archive.BASE) and filename.split("-")[0] in fa.RATES:
        folder = (
            data.ROOT
            if filename.endswith(("-2024-03.zip", "-2024-04.zip"))
            else Path("artifacts/dec14-filter-v1")
        )
    else:
        folder = ROOT
    return store.safe_path(folder / "public" / filename)


def verify():
    p = plan()
    remote, existing = first.sources(p)
    r = fa.read(ROOT / "archives.json")
    check(r["protocol"] == LOCK and [row["url"] for row in r["files"]] == remote + existing, "unknown source")
    for row in r["files"]:
        fa.verify(path_for(row["url"]), row)
    return r


def fetch():
    remote, existing = first.sources(plan())
    api = data.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = set(remote) | {u + ".CHECKSUM" for u in remote}
    records = []
    try:
        for u in remote + existing:
            data.yield_for_desk()
            f = path_for(u)
            s = store.safe_path(f.with_suffix(".zip.CHECKSUM"))
            if u in remote:
                check(f.parent == (ROOT / "public").resolve(), "write outside test folder")
                if not s.exists():
                    raw = api.read(u + ".CHECKSUM", 512)
                    data.archive.checksum(raw, f.name)
                    store.publish_file(s, data=raw)
                if not f.exists():
                    expected = data.archive.checksum(s.read_bytes(), f.name)
                    store.publish_file(
                        f, data=api.read(u, 8_000_000 if "/spot/" in u else 65536), expected=expected
                    )
            row = {"url": u, "bytes": f.stat().st_size, "sha256": store.digest(f)}
            fa.verify(f, row)
            records.append(row)
            print(len(records), f.name, row["bytes"], flush=True)
    finally:
        api.close()
    store.publish_file(
        ROOT / "archives.json",
        data=store.encode(
            {
                "protocol": LOCK,
                "files": records,
                "public_bytes": sum(r["bytes"] for r in records if r["url"] in remote),
            }
        ),
    )
    verify()


if __name__ == "__main__":
    fa.archive.retry_fetch(fetch)
