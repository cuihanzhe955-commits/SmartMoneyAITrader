"""Checksum-pinned, sealed monthly data for the cash-aware ranking experiment."""

import json
from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_spread_archives as source
from scripts import spot_tide_archives as tide

ROOT = Path("artifacts/dec16-choice-v1")
MONTHS = tide.MONTHS
GROUPS = {
    "A": (
        "ACHUSDT",
        "ARKMUSDT",
        "BTCUSDT",
        "COTIUSDT",
        "ETHUSDT",
        "EIGENUSDT",
        "GMTUSDT",
        "VIRTUALUSDT",
    ),
    "B": (
        "CKBUSDT",
        "GLMUSDT",
        "BTCUSDT",
        "PEOPLEUSDT",
        "ETHUSDT",
        "TRBUSDT",
        "TWTUSDT",
        "YFIUSDT",
    ),
}
ASSETS = tuple(dict.fromkeys(s for group in GROUPS.values() for s in group))
TARGETS = tuple(symbol for symbol in ASSETS if symbol not in tide.CONTEXT_ASSETS)
arch = tide.arch
check = store.require


def _url(symbol, unit):
    return arch.ds.archive.archive_url(symbol, unit)


def sources(p):
    """Only the frozen cohort. BTC/ETH use the same historical files as Tide."""
    check(
        tuple(p.get("months", ())) == MONTHS
        and p.get("groups") == {k: list(v) for k, v in GROUPS.items()}
        and tuple(p.get("targets", ())) == TARGETS,
        "archive cohort differs from the frozen two-cohort panel",
    )
    context = tide.sources(
        {"months": MONTHS, "assets": tide.ASSETS, "targets": tide.TARGETS}
    )
    return {
        url: context[url]
        if symbol in tide.CONTEXT_ASSETS
        else ROOT / "public" / url.rsplit("/", 1)[1]
        for unit in MONTHS
        for symbol in ASSETS
        for url in [_url(symbol, unit)]
    }


def _frozen(p):
    raw = tide.severity._json_bytes(ROOT / "source-checksums.json", 262_144)
    check(store.sha(raw) == p["checksums"], "pinned source checksum manifest changed")
    rows = json.loads(raw)
    check(
        isinstance(rows, dict) and set(rows) == set(TARGETS),
        "wrong pinned target roster",
    )
    pins = {}
    for symbol, items in rows.items():
        check(
            isinstance(items, dict)
            and set(items) == {_url(symbol, unit) for unit in MONTHS},
            "wrong pinned month roster",
        )
        pins.update({url: store.checked_id(value) for url, value in items.items()})
    return pins


def _binding(p):
    protocol = tide.severity._json_bytes(ROOT / "protocol.json", 262_144)
    seal = tide.severity._json_bytes(ROOT / "sealed.json", 262_144)
    binding = {
        "protocol": store.sha(protocol),
        "model": store.digest(store.safe_path(ROOT / "models/model.json")),
    }
    receipt = json.loads(seal)
    check(
        p == json.loads(protocol)
        and isinstance(receipt, dict)
        and all(receipt.get(key) == value for key, value in binding.items()),
        "archive access requires a matching protocol and model seal",
    )
    return {**binding, "seal": store.sha(seal)}


def _receipt(p, expected):
    binding = _binding(p)
    pins = _frozen(p)
    manifest = json.loads(tide.severity._json_bytes(ROOT / "archives.json", 262_144))
    rows = manifest.get("files") if isinstance(manifest, dict) else None
    check(
        isinstance(rows, list)
        and manifest.get("binding") == binding
        and all(
            isinstance(row, dict) and set(row) == {"url", "bytes", "sha256"}
            for row in rows
        )
        and [row["url"] for row in rows] == list(expected),
        "archive receipt differs from frozen two-cohort panel",
    )
    result = {row["url"]: row for row in rows}
    check(
        all(result[url]["sha256"] == pin for url, pin in pins.items()),
        "archive receipt differs from source checksum",
    )
    return result


def inventory(p):
    expected = sources(p)
    result = {}
    for url, row in _receipt(p, expected).items():
        path = store.safe_path(expected[url])
        arch._verify(path, row, url)
        result[url] = path, row
    return result


def fetch(p):
    """Validate the sealed forecast and archive receipts, preserving valid downloads."""
    binding = _binding(p)
    pins = _frozen(p)
    expected = {url: store.safe_path(path) for url, path in sources(p).items()}
    manifest = store.safe_path(ROOT / "archives.json")
    if manifest.exists():
        return inventory(p)
    with store.exclusive(ROOT / "archives.lock.txt"):
        if manifest.exists():
            return inventory(p)
        check(
            _binding(p) == binding and _frozen(p) == pins,
            "archive seal changed before retrieval",
        )
        shared = {}
        for url, path in expected.items():
            if url not in pins:
                shared[url] = arch._entry(path, url)
                tide.swing._spot(path, path.stem[-7:])
        own = source._targets({url: expected[url] for url in pins}, pins)
        check(
            _binding(p) == binding and _frozen(p) == pins,
            "archive seal changed during retrieval",
        )
        records = shared | own
        check(records.keys() == expected.keys(), "incomplete archive intake")
        store.publish_file(
            manifest,
            data=store.encode(
                {"binding": binding, "files": [records[url] for url in expected]}
            ),
        )
        return inventory(p)


def _month_files(p, files, unit, group):
    expected = sources(p)
    check(
        unit in MONTHS and files.keys() == expected.keys(),
        "unexpected archive roster or month",
    )
    pinned = _receipt(p, expected)
    for symbol in GROUPS[group]:
        url = _url(symbol, unit)
        path, row = files[url]
        allowed = store.safe_path(expected[url])
        check(
            Path(path).absolute() == allowed and row == pinned[url],
            "archive entry differs from receipt",
        )
        arch._verify(allowed, row, url)
        yield allowed


class Panel:
    """Read one of the two predeclared six-coin cohorts. Never mix the two forecasts."""

    def __init__(self, protocol, files, group, observer):
        check(
            group in GROUPS and files.keys() == sources(protocol).keys(),
            "invalid group",
        )
        self.protocol = protocol
        self.files = files
        self.group = group
        self.observer = observer

    def inventory(self, p):
        check(
            tuple(p["assets"]) == GROUPS[self.group]
            and tuple(p["targets"])
            == tuple(x for x in GROUPS[self.group] if x in TARGETS)
            and tuple(p["months"]) == MONTHS,
            "panel order changed",
        )
        return self.files

    def read(self, p, files, unit):
        bars, tape = zip(
            *(
                tide.swing._spot(path, unit)
                for path in _month_files(self.protocol, files, unit, self.group)
            )
        )
        result = np.column_stack(bars), np.stack(tape, axis=1)
        self.observer(unit, *result)
        return result

    def independent_closes(self, p, files, unit):
        return np.column_stack(
            [
                tide.ledger._minute_closes(path, path.stem, unit)
                for path in _month_files(self.protocol, files, unit, self.group)
            ]
        )
