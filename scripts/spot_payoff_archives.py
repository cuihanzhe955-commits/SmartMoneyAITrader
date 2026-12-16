"""Frozen monthly Binance spot inputs for the offline payoff panel."""

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_severity_archives as severity
from scripts import spot_severity_ledger as ledger
from scripts.spot_tail_data import arch

ROOT = Path("artifacts/dec15-payoff-v1")
MONTHS = tuple(f"2026-{month:02d}" for month in range(1, 12))
ASSETS = (
    "GRTUSDT",
    "ICPUSDT",
    "BTCUSDT",
    "KSMUSDT",
    "ETHUSDT",
    "LDOUSDT",
    "MANAUSDT",
    "XTZUSDT",
)
CONTEXT_ASSETS = ("BTCUSDT", "ETHUSDT")
check = store.require


def sources(p):
    """Map the fixed official monthly URLs to their expected ZIP locations."""
    check(
        tuple(p.get("months", ())) == MONTHS and tuple(p.get("assets", ())) == ASSETS,
        "archive cohort differs from the frozen payoff panel",
    )
    files = {}
    for month in MONTHS:
        for symbol in ASSETS:
            url = arch.ds.archive.archive_url(symbol, month)
            folder = ROOT / "public"
            if symbol in CONTEXT_ASSETS:
                folder = (
                    arch.CONTEXT / "gpu2/four_hour/public"
                    if month <= "2026-03"
                    else Path("artifacts/dec14-amplitude-v2/public")
                )
            files[url] = folder / url.rsplit("/", 1)[-1]
    return files


def _binding(p):
    protocol = severity._json_bytes(ROOT / "protocol.json", 262_144)
    seal = severity._json_bytes(ROOT / "sealed.json", 262_144)
    check(p == json.loads(protocol), "archive plan differs from the frozen protocol")
    receipt = json.loads(seal)
    model_path = store.safe_path(ROOT / "models/model.json")
    check(model_path.is_file(), "sealed model manifest missing")
    binding = {"protocol": store.sha(protocol), "model": store.digest(model_path)}
    check(
        isinstance(receipt, dict)
        and all(receipt.get(key) == digest for key, digest in binding.items()),
        "archive access requires a matching protocol and model seal",
    )
    return {**binding, "seal": store.sha(seal)}


def inventory(p):
    """Verify the immutable receipt and every local official ZIP/checksum pair."""
    expected = sources(p)
    binding = _binding(p)
    receipt = json.loads(severity._json_bytes(ROOT / "archives.json", 262_144))
    rows = receipt["files"]
    check(
        receipt["binding"] == binding
        and [row["url"] for row in rows] == list(expected),
        "archive receipt differs from the frozen payoff panel",
    )
    files = {}
    for row in rows:
        url = row["url"]
        path = store.safe_path(expected[url])
        arch._verify(path, row, url)
        files[url] = path, row
    return files


def fetch(p):
    """Retain the public monthly pairs and publish a receipt after full validation."""
    binding = _binding(p)
    expected = {url: store.safe_path(path) for url, path in sources(p).items()}
    manifest = store.safe_path(ROOT / "archives.json")
    if manifest.exists():
        return inventory(p)

    own_folder = store.safe_path(ROOT / "public")
    context = {}
    for url, path in expected.items():
        if path.parent != own_folder:
            context[url] = arch._entry(path, url)
            _spot(path, path.stem[-7:])

    remote = set(expected) - context.keys()
    check(_binding(p) == binding, "archive seal changed before retrieval")
    api = arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = remote | {url + ".CHECKSUM" for url in remote}
    rows = []
    try:
        for url, path in expected.items():
            if url in context:
                rows.append(context[url])
                continue
            try:
                row = arch._entry(path, url, api)
                _spot(path, path.stem[-7:])
                rows.append(row)
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"payoff archive unavailable at {url}: {error}"
                ) from error
    finally:
        api.close()
    check(_binding(p) == binding, "archive seal changed during retrieval")
    store.publish_file(manifest, data=store.encode({"binding": binding, "files": rows}))
    return inventory(p)


def _spot(path, month):
    try:
        rows = arch._load(path, False)
        count = arch.flow.size(month)
        severity._complete(rows, month, count)
        close, tape = arch._spot(rows, month)
        check(
            close.shape == (count,)
            and tape.shape == (count, 3)
            and np.isfinite(close).all()
            and np.isfinite(tape).all(),
            "invalid price or tape coverage",
        )
        return close, tape
    except (BadZipFile, OSError, ValueError) as error:
        raise ValueError(f"invalid spot archive {path.name}: {error}") from error


def _month_files(p, files, month):
    expected = sources(p)
    check(month in MONTHS, f"undeclared payoff month: {month}")
    for symbol in ASSETS:
        url = arch.ds.archive.archive_url(symbol, month)
        check(url in files, f"missing declared archive: {url}")
        path, row = files[url]
        path = store.safe_path(path)
        check(path == store.safe_path(expected[url]), f"unexpected path for {url}")
        arch._verify(path, row, url)
        yield path


def read(p, files, month):
    """Return minute closes and quote/taker/trade-count tape in fixed asset order."""
    bars, tape = zip(*(_spot(path, month) for path in _month_files(p, files, month)))
    return np.column_stack(bars), np.stack(tape, axis=1)


def independent_paths(p, files, month):
    """Rebuild the decision stamps and minute price paths from raw closes."""
    closes = [
        ledger._minute_closes(path, path.stem, month)
        for path in _month_files(p, files, month)
    ]
    return ledger._month_paths(np.column_stack(closes), month)
