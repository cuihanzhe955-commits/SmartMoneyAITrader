"""Only the frozen public spot ZIPs. One repeated byte-identical block may be proved via its day ZIP."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.client import IncompleteRead
from io import BytesIO
from itertools import pairwise
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts import spot_choice_archives as old
from scripts import spot_echo_panel as derived
from scripts import spot_factor_roster as roster
from scripts import spot_model_store as store
from scripts.spot_minute_echo import reconcile
from scripts.spot_model_store import require as check

ROOT = roster.ROOT
arch = old.arch
MONTHS = old.MONTHS


def groups():
    result = json.loads(store.safe_path(ROOT / "groups.json").read_bytes())
    chosen = {
        g: [s.removesuffix("USDT") for s in members if s not in old.tide.CONTEXT_ASSETS]
        for g, members in result.items()
    }
    check(roster.roster(chosen) == result, "frozen cohort mismatch")
    return result


def sources(p):
    check(
        p["groups"] == groups() and tuple(p["months"]) == MONTHS,
        "calendar or asset drift",
    )
    context = old.tide.sources(
        {"months": MONTHS, "assets": old.tide.ASSETS, "targets": old.tide.TARGETS}
    )
    assets = list(dict.fromkeys(s for v in p["groups"].values() for s in v))
    return {
        u: context[u]
        if symbol in old.tide.CONTEXT_ASSETS
        else ROOT / "public" / u.split("/")[-1]
        for m in MONTHS
        for symbol in assets
        for u in [old._url(symbol, m)]
    }


def pins(p):
    raw = store.safe_path(ROOT / "source-checksums.json").read_bytes()
    check(store.sha(raw) == p["checksums"], "checksum lock changed")
    records = json.loads(raw)
    check(set(records) == set(p["targets"]) and len(records) == 12, "wrong targets")
    result = {}
    for symbol, items in records.items():
        check(set(items) == {old._url(symbol, m) for m in MONTHS}, "month coverage")
        result.update({url: store.checked_id(v) for url, v in items.items()})
    return result


def binding(p):
    seal = store.safe_path(ROOT / "sealed.json").read_bytes()
    expected = {
        "model": store.digest(ROOT / "models/model.json"),
        "protocol": store.digest(ROOT / "protocol.json"),
    }
    check(
        p == json.loads((ROOT / "protocol.json").read_bytes())
        and json.loads(seal) == expected
        and json.loads((ROOT / "replicas.json").read_bytes())["model"]
        == expected["model"],
        "no sealed and backed-up forecast",
    )
    return {**expected, "seal": store.sha(seal)}


def echo(path, allow_public):
    rows = derived.csv_lines(path)
    symbol, month = path.stem.split("-1m-")
    count = old.tide.swing.arch.flow.size(month)
    check(0 < len(rows) - count <= 1440, "not a recoverable repetition")
    times = [int(row.partition(b",")[0]) for row in rows]
    jumps = [b for a, b in pairwise(times) if b <= a]
    check(len(jumps) == 1, "expected one repeated block")
    day = datetime.fromtimestamp(jumps[0] // 1000000, UTC).date().isoformat()
    check(day[:7] == month, "outside month")
    name = f"{symbol}-1m-{day}.zip"
    url = f"https://data.binance.vision/data/spot/daily/klines/{symbol}/1m/{name}"
    dayfile = store.safe_path(ROOT / "daily-proof" / name)
    api = None
    try:
        if allow_public:
            api = arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
            api.allow = {url, url + ".CHECKSUM"}
        receipt = arch._entry(dayfile, url, api)
    finally:
        if api is not None:
            api.close()
    clean, repeats = reconcile(rows, derived.csv_lines(dayfile), day)
    out = store.safe_path(ROOT / "derived" / path.name)
    if allow_public:
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr(
                ZipInfo(path.stem + ".csv"),
                b"\n".join(clean) + b"\n",
                compress_type=ZIP_DEFLATED,
                compresslevel=6,
            )
        store.publish_file(out, data=buf.getvalue())
    check(derived.csv_lines(out) == clean, "derived content mismatch")
    old.tide.swing._spot(out, month)
    return out, {
        "daily": receipt,
        "count": len(clean),
        "removed": repeats,
        "derived": store.digest(out),
    }


def fetch(p):
    locked, expected, identity = pins(p), sources(p), binding(p)
    allow = set(locked) | {u + ".CHECKSUM" for u in locked}

    def one(url):
        path = store.safe_path(expected[url])
        if url not in locked:
            row = arch._entry(path, url)
            old.tide.swing._spot(path, path.stem[-7:])
            return row
        try:
            return old.source._target(url, path, allow, locked[url])
        except ValueError as error:
            if "incomplete or off-grid spot minutes" not in str(error):
                raise
            row = arch._entry(path, url)
            check(row["sha256"] == locked[url], "raw archive drift")
            try:
                _, row["echo"] = echo(path, True)
            except (IncompleteRead, OSError) as exc:
                raise ValueError(f"spread archive unavailable at {url}: {exc}") from exc
            return row

    with (
        store.exclusive(ROOT / "archives.lock.txt"),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        rows = []
        for row in pool.map(one, expected):
            rows.append(row)
            print(
                "verified",
                len(rows),
                row["url"].split("/")[-1],
                row.get("echo", {}).get("removed", 0),
                flush=True,
            )
        check(
            len(rows) == 196 and identity == binding(p) and pins(p) == locked,
            "source drift",
        )
        store.publish_file(
            ROOT / "archives.json",
            data=store.encode({"binding": identity, "files": rows}),
        )


def inventory(p):
    raw = json.loads(store.safe_path(ROOT / "archives.json").read_bytes())
    expected, locked = sources(p), pins(p)
    check(
        raw["binding"] == binding(p)
        and [r["url"] for r in raw["files"]] == list(expected),
        "archive binding",
    )
    result = {}
    for z in raw["files"]:
        row = dict(z)
        record = row.pop("echo", None)
        url = row["url"]
        path = store.safe_path(expected[url])
        check(
            set(row) == {"bytes", "sha256", "url"}
            and (url not in locked or locked[url] == row["sha256"]),
            "unverified record",
        )
        arch._verify(path, row, url)
        out, digest = path, row["sha256"]
        if record is not None:
            check(url in locked, "unexpected context repair")
            out, proof = echo(path, False)
            check(proof == record, "daily attestation mismatch")
            digest = proof["derived"]
        result[url] = (path, row, out, digest)
    return result


class Panel(derived.Panel):
    def __init__(self, p, group, observer, files):
        self.group, self.observer = group, observer
        self.assets = tuple(p["groups"][group])
        self.paths = {
            (m, s): files[old._url(s, m)] for m in MONTHS for s in self.assets
        }

    def inventory(self, p):
        check(
            tuple(p["assets"]) == self.assets
            and tuple(p["months"]) == MONTHS
            and tuple(p["targets"])
            == tuple(s for s in self.assets if s not in old.tide.CONTEXT_ASSETS),
            "factor panel drift",
        )
        return self.paths
