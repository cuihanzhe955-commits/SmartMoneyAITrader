"""Intake and read the sealed monthly spot archives for the offline tide panel."""

import json
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from http.client import IncompleteRead
from pathlib import Path

import numpy as np

from scripts import spot_anchor_archives as anchor
from scripts import spot_model_store as store
from scripts import spot_severity_archives as severity
from scripts import spot_severity_ledger as ledger
from scripts import spot_swing_archives as swing

ROOT = Path("artifacts/dec16-tide-v1")
MONTHS = anchor.MONTHS
ASSETS = (
    "AXSUSDT",
    "GALAUSDT",
    "BTCUSDT",
    "LPTUSDT",
    "ETHUSDT",
    "MASKUSDT",
    "ROSEUSDT",
    "SNXUSDT",
)
CONTEXT_ASSETS = anchor.CONTEXT_ASSETS
TARGETS = tuple(symbol for symbol in ASSETS if symbol not in CONTEXT_ASSETS)
arch = anchor.arch
check = store.require


def sources(p):
    """Map frozen monthly URLs to their exact ZIP paths in cohort order."""
    check(
        tuple(p.get("months", ())) == MONTHS
        and tuple(p.get("assets", ())) == ASSETS
        and tuple(p.get("targets", ())) == TARGETS,
        "archive cohort differs from the frozen tide panel",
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


def _receipt(p, expected):
    binding = _binding(p)
    receipt = json.loads(severity._json_bytes(ROOT / "archives.json", 262_144))
    rows = receipt.get("files") if isinstance(receipt, dict) else None
    check(
        isinstance(rows, list)
        and receipt.get("binding") == binding
        and all(
            isinstance(row, dict) and set(row) == {"url", "bytes", "sha256"}
            for row in rows
        )
        and [row["url"] for row in rows] == list(expected),
        "archive receipt differs from the frozen tide panel",
    )
    return {row["url"]: row for row in rows}


def inventory(p):
    """Verify the full write-once receipt and its listed checksum pairs."""
    expected = sources(p)
    files = {}
    for url, row in _receipt(p, expected).items():
        path = store.safe_path(expected[url])
        arch._verify(path, row, url)
        files[url] = path, row
    return files


def _target(url, path, allow):
    api = None
    try:
        if not (path.exists() and arch._sidecar(path).exists()):
            api = arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
            api.allow = set(allow)
        row = arch._entry(path, url, api)
        swing._spot(path, path.stem[-7:])
        return row
    except (IncompleteRead, OSError, ValueError) as error:
        raise ValueError(f"tide archive unavailable at {url}: {error}") from error
    finally:
        if api is not None:
            api.close()


def _targets(remote):
    allow = set(remote) | {url + ".CHECKSUM" for url in remote}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            url: pool.submit(_target, url, path, allow) for url, path in remote.items()
        }
        done, pending = wait(jobs.values(), return_when=FIRST_EXCEPTION)
        for job in pending:
            job.cancel()
        return {url: job.result() for url, job in jobs.items() if job in done}


def fetch(p):
    """Retain verified pairs and publish a receipt only after validating full coverage."""
    binding = _binding(p)
    expected = {url: store.safe_path(path) for url, path in sources(p).items()}
    check(
        len(set(expected.values())) == len(expected), "duplicate archive destinations"
    )
    manifest = store.safe_path(ROOT / "archives.json")
    if manifest.exists():
        return inventory(p)

    with store.exclusive(ROOT / "archives.lock.txt"):
        if manifest.exists():
            return inventory(p)
        own_folder = store.safe_path(ROOT / "public")
        local, remote = {}, {}
        for url, path in expected.items():
            if path.parent == own_folder:
                remote[url] = path
            else:
                local[url] = arch._entry(path, url)
                swing._spot(path, path.stem[-7:])

        check(_binding(p) == binding, "archive seal changed before retrieval")
        found = local | _targets(remote)
        check(_binding(p) == binding, "archive seal changed during retrieval")
        rows = [found[url] for url in expected]
        store.publish_file(
            manifest, data=store.encode({"binding": binding, "files": rows})
        )
        return inventory(p)


def _month_files(p, files, unit):
    expected = sources(p)
    check(unit in MONTHS, f"undeclared tide month: {unit}")
    pinned = _receipt(p, expected)
    for symbol in ASSETS:
        url = arch.ds.archive.archive_url(symbol, unit)
        check(url in files, f"missing declared archive: {url}")
        path, row = files[url]
        allowed_path = store.safe_path(expected[url])
        check(Path(path).absolute() == allowed_path, f"unexpected path for {url}")
        check(row == pinned[url], f"archive entry differs from receipt: {url}")
        arch._verify(allowed_path, pinned[url], url)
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
