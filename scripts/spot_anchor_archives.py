"""Intake and read the sealed monthly spot archives for the offline anchor panel."""

import json
from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_severity_archives as severity
from scripts import spot_severity_ledger as ledger
from scripts import spot_swing_archives as swing

ROOT = Path("artifacts/dec15-anchor-v1")
MONTHS = ("2025-10", "2025-11", "2025-12") + swing.CROSS_MONTHS
ASSETS = (
    "BATUSDT",
    "DASHUSDT",
    "BTCUSDT",
    "NEOUSDT",
    "ETHUSDT",
    "QTUMUSDT",
    "ZILUSDT",
    "ZRXUSDT",
)
CONTEXT_ASSETS = swing.CONTEXT_ASSETS
TARGETS = tuple(symbol for symbol in ASSETS if symbol not in CONTEXT_ASSETS)
arch = severity.arch
check = store.require


def sources(p):
    """Map the frozen monthly URLs to their exact ZIP paths in cohort order."""
    check(
        tuple(p.get("months", ())) == MONTHS
        and tuple(p.get("assets", ())) == ASSETS
        and tuple(p.get("targets", ())) == TARGETS,
        "archive cohort differs from the frozen anchor panel",
    )
    files = {}
    for month in MONTHS:
        for symbol in ASSETS:
            url = arch.ds.archive.archive_url(symbol, month)
            if symbol not in CONTEXT_ASSETS:
                folder = ROOT / "public"
            elif month <= "2025-12":
                folder = arch.CONTEXT / "gpu2/public"
            elif month <= "2026-03":
                folder = arch.CONTEXT / "gpu2/four_hour/public"
            else:
                folder = Path("artifacts/dec14-amplitude-v2/public")
            files[url] = folder / url.rsplit("/", 1)[-1]
    return files


def _binding(p):
    protocol = severity._json_bytes(ROOT / "protocol.json", 262_144)
    seal = severity._json_bytes(ROOT / "sealed.json", 262_144)
    check(p == json.loads(protocol), "archive plan differs from the frozen protocol")
    model = store.safe_path(ROOT / "models/model.json")
    check(model.is_file(), "sealed model manifest missing")
    binding = {"protocol": store.sha(protocol), "model": store.digest(model)}
    receipt = json.loads(seal)
    check(
        isinstance(receipt, dict)
        and all(receipt.get(key) == digest for key, digest in binding.items()),
        "archive access requires a matching protocol and model seal",
    )
    return {**binding, "seal": store.sha(seal)}


def inventory(p):
    """Verify the write-once receipt and the listed checksum pairs."""
    expected = sources(p)
    binding = _binding(p)
    receipt = json.loads(severity._json_bytes(ROOT / "archives.json", 262_144))
    rows = receipt.get("files") if isinstance(receipt, dict) else None
    check(
        isinstance(rows, list)
        and receipt.get("binding") == binding
        and all(isinstance(row, dict) for row in rows)
        and [row.get("url") for row in rows] == list(expected),
        "archive receipt differs from the frozen anchor panel",
    )
    files = {}
    for row in rows:
        url = row["url"]
        path = store.safe_path(expected[url])
        arch._verify(path, row, url)
        files[url] = path, row
    return files


def fetch(p):
    """Validate local context, retain public target pairs, and publish full coverage."""
    binding = _binding(p)
    expected = {url: store.safe_path(path) for url, path in sources(p).items()}
    manifest = store.safe_path(ROOT / "archives.json")
    if manifest.exists():
        return inventory(p)

    own_folder = store.safe_path(ROOT / "public")
    local = {}
    for url, path in expected.items():
        if path.parent != own_folder:
            local[url] = arch._entry(path, url)
            swing._spot(path, path.stem[-7:])

    remote = expected.keys() - local.keys()
    check(_binding(p) == binding, "archive seal changed before retrieval")
    api = arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = remote | {url + ".CHECKSUM" for url in remote}
    rows = []
    try:
        for url, path in expected.items():
            if url in local:
                rows.append(local[url])
                continue
            try:
                row = arch._entry(path, url, api)
                swing._spot(path, path.stem[-7:])
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"anchor archive unavailable at {url}: {error}"
                ) from error
            rows.append(row)
    finally:
        api.close()
    check(_binding(p) == binding, "archive seal changed during retrieval")
    store.publish_file(manifest, data=store.encode({"binding": binding, "files": rows}))
    return inventory(p)


def _month_files(p, files, unit):
    expected = sources(p)
    check(unit in MONTHS, f"undeclared anchor month: {unit}")
    for symbol in ASSETS:
        url = arch.ds.archive.archive_url(symbol, unit)
        check(url in files, f"missing declared archive: {url}")
        path, row = files[url]
        check(
            Path(path).absolute() == expected[url].absolute(),
            f"unexpected path for {url}",
        )
        allowed_path = store.safe_path(expected[url])
        arch._verify(allowed_path, row, url)
        yield allowed_path


def read(p, files, unit):
    """Return minute closes and quote/taker/trade-count tape in frozen asset order."""
    bars, tape = zip(
        *(swing._spot(path, unit) for path in _month_files(p, files, unit))
    )
    return np.column_stack(bars), np.stack(tape, axis=1)


def independent_closes(p, files, unit):
    """Read raw minute closes with the separate ledger parser."""
    return np.column_stack(
        [
            ledger._minute_closes(path, path.stem, unit)
            for path in _month_files(p, files, unit)
        ]
    )
