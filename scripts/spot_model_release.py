"""Append-only recovery sets for local research. No accounts, feeds, or deployment hooks."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts import spot_model_backup as bk
from scripts import spot_model_store as store

require = store.require
BASE = "baseline-b5f0ec9f3e6a5b0c342b1f999992fb23dd6de0302a43dc93c20b084f753bb770.json"


def checked_release(vault, name):
    require(Path(name).name == name, "expected receipt name")
    vault.release(name)
    return bk.read(vault.root / "releases" / name)


def extend(name, family, files, parent_family, **metadata):
    """One immutable receipt binds all prior groups and the additional package."""
    a, b = bk.open_pair()
    with store.exclusive(a.root / "locks" / "preserve.lock"):
        book = checked_release(a, name)
        require(book == checked_release(b, name) and family not in book, "inconsistent catalog")
        old = set()
        for r in book.values():
            m = a.manifest(r["version"])
            require(m == b.manifest(r["version"]), "missing parent manifest")
            old.update(m["files"])
        require(not old.intersection(files), "overlapping recovery sets")
        store.valid_names([*old, *files])
        info = {"previous_release": name, "live": False, "promotion": False, "details": metadata}
        ver = a.publish(family, files, info, parent=book[parent_family]["version"])
        a.replicate(ver, b)
        require(a.verify(ver) == b.verify(ver), "replica mismatch")
        book[family] = dict(
            version=ver, files=len(files), bytes=sum(p.stat().st_size for p in files.values()), **info
        )
        encoded = store.encode(book)
        receipt = "baseline-" + store.sha(encoded) + ".json"
        for disk in [b, a]:
            store.publish_file(disk.root / "releases" / receipt, data=encoded)
            require(checked_release(disk, receipt) == book, "receipt failed readback")
        store.publish_file(bk.RUN / "reports" / receipt, data=encoded)
    print(f"{family} {ver}  files={len(files)}  release={receipt}", flush=True)
    return receipt


def locate(family, previous):
    """Explicit predecessor, no guessing by file modification time."""
    a, b = bk.open_pair()
    matches = []
    for r in (a.root / "releases").glob("baseline-*.json"):
        rec = checked_release(a, r.name)
        if [k for k, v in rec.items() if v.get("previous_release") == previous] == [family] and len(
            rec
        ) == len(checked_release(a, previous)) + 1:
            require(checked_release(b, r.name) == rec, "not mirrored")
            matches.append(r.name)
    require(len(matches) == 1, "missing or ambiguous release")
    return matches[0]


def rebuild(receipt):
    """Reconstitute a replacement E: vault from a verified F: release, never overwrite."""
    b = store.Vault(bk.BACKUP)
    book = checked_release(b, receipt)
    require(not bk.PRIMARY.exists() or (bk.PRIMARY / "VAULT-v1").is_file(), "unowned primary")
    a, _ = bk.open_pair(create=True)
    for item in book.values():
        v = item["version"]
        b.replicate(v, a)
        a.verify(v)
    names = {receipt} | {item["previous_release"] for item in book.values() if "previous_release" in item}
    for name in sorted(names):
        manifest = checked_release(b, name)
        require(all(book.get(k) == v for k, v in manifest.items()), "not an ancestor")
        store.publish_file(a.root / "releases" / name, data=store.encode(manifest), expected=name[9:-5])
    require(checked_release(a, receipt) == book, "rebuild failed")
    print("verified", receipt, len(book))


def legacy():
    bk.pinned()
    files = {}
    home = Path("artifacts/dec01-profitability")
    src = home / "market/data-manifest.json"
    require(
        store.digest(src) == bk.read(bk.SHADOW / "plan.json")["minute_hash"], "unrecognized early archive"
    )
    rows = bk.read(src)
    require(len(rows) == 32, "incomplete early data")
    bk.put(files, src)
    for r in rows:
        f = src.parent / r["url"].rsplit("/", 1)[1]
        require(
            bk.PUBLIC.fullmatch(f.name)
            and f.suffix == ".zip"
            and store.digest(f) == r["sha256"]
            and f.stat().st_size == r["bytes"],
            "early archive mismatch",
        )
        bk.put(files, f)
    for f in ("experiment-plan.json", "trained_model.json"):
        bk.put(files, home / f)
    # Preserve old research even where the model failed its profit test.
    poly = Path("artifacts/dec09-polymarket-directional")
    for f in ("frozen-models.json", "protocol.json"):
        bk.put(files, poly / f)
    for f in (
        "scripts/research_polymarket_directional.py",
        "scripts/research_polymarket_l2_replay.py",
        "scripts/spot_model_release.py",
        "docs/SPOT_MODEL_RECOVERY.md",
    ):
        bk.put(files, Path(f))
    roots = [
        "spot/market",
        "spot/calendar",
        "execution/market",
        "forest/transfer",
        "payoff/market",
        "risk-budget/market",
    ]
    n = 0
    for folder in roots:
        parent = Path("artifacts/dec12-weekly-" + folder)
        batch = list(parent.glob("*.zip"))
        require(batch, "empty early history")
        for f in batch:
            c = f.with_suffix(".zip.CHECKSUM")
            require(
                bk.PUBLIC.fullmatch(f.name) and store.digest(f) == c.read_text("ascii").split()[0].lower(),
                "weekly archive mismatch",
            )
            bk.put(files, f)
            bk.put(files, c)
            n += 1
        bk.take(files, parent, ("data-manifest.json", "calendar-lock.json"))
    require(n == 1291, "weekly archive count changed")
    bk.put(files, bk.RUN / "reports/verified-cold-02.json")
    bk.put(files, bk.RUN / "checks/drill-a72bf0757e70/comparison.json")
    receipt = extend(BASE, "legacy-history", files, "source-dec14", weekly_zips=n, early_zips=32)
    _, b = bk.open_pair()
    for dest in (b.root, bk.PRIMARY):
        store.publish_file(
            dest / "tools" / "recovery-guide-v1.md", data=Path("docs/SPOT_MODEL_RECOVERY.md").read_bytes()
        )
        store.publish_file(dest / "tools" / "history-v1.txt", data=(receipt + "\n").encode("ascii"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["history", "rebuild"])
    ap.add_argument("--release")
    args = ap.parse_args()
    if args.action == "history":
        legacy()
    else:
        require(args.release, "supply the exact receipt filename")
        rebuild(args.release)
