"""Read the frozen Binance historical archives for the two offline swing panels."""

import json
import re
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_severity_archives as severity
from scripts import spot_severity_ledger as ledger

ROOT = Path("artifacts/dec15-swing-v1")
CROSS_MONTHS = severity.CROSS_MONTHS
RECENT_DAYS = tuple(f"2026-12-{day:02d}" for day in range(10, 15))
PANELS = ("cross", "recent")
CONTEXT_ASSETS = ("BTCUSDT", "ETHUSDT")
MINUTES_PER_DAY = severity.MINUTES_PER_DAY
arch = severity.arch
check = store.require


def _url(symbol, period):
    base = arch.ds.archive.BASE if len(period) == 7 else arch.ds.DAYBASE
    return f"{base}{symbol}/1m/{symbol}-1m-{period}.zip"


def sources(p, panel):
    """Map each declared historical URL to its expected local ZIP path."""
    check(panel in PANELS, "unknown archive panel")
    assets = tuple(p.get("assets", ()))
    check(
        len(assets) == 8
        and all(
            isinstance(asset, str) and re.fullmatch(r"[A-Z0-9]+", asset)
            for asset in assets
        )
        and len(set(assets)) == 8
        and (assets[2], assets[4]) == CONTEXT_ASSETS
        and (*assets[:2], assets[3], *assets[5:]) == tuple(p.get("targets", ()))
        and tuple(p.get("months", ())) == CROSS_MONTHS
        and tuple(p.get("days", ())) == RECENT_DAYS,
        "archive cohort differs from the frozen swing panels",
    )
    files = {}
    periods = CROSS_MONTHS if panel == "cross" else RECENT_DAYS
    for period in periods:
        for symbol in assets:
            url = _url(symbol, period)
            folder = ROOT / "public"
            if panel == "cross" and symbol in CONTEXT_ASSETS:
                folder = (
                    arch.CONTEXT / "gpu2/four_hour/public"
                    if period <= "2026-03"
                    else Path("artifacts/dec14-amplitude-v2/public")
                )
            files[url] = folder / url.rsplit("/", 1)[-1]
    return files


def _binding(p):
    protocol = severity._json_bytes(ROOT / "protocol.json", 262_144)
    seal = severity._json_bytes(ROOT / "sealed.json", 262_144)
    check(p == json.loads(protocol), "archive plan differs from the frozen protocol")
    receipt = json.loads(seal)
    model = store.safe_path(ROOT / "models/model.json")
    check(model.is_file(), "sealed model manifest missing")
    binding = {"protocol": store.sha(protocol), "model": store.digest(model)}
    check(
        isinstance(receipt, dict)
        and all(receipt.get(key) == digest for key, digest in binding.items()),
        "archive access requires a matching protocol and model seal",
    )
    return {**binding, "seal": store.sha(seal)}


def inventory(p, panel):
    """Verify a panel receipt and the local ZIP/checksum pairs it identifies."""
    expected = sources(p, panel)
    receipt_path = ROOT / f"archives-{panel}.json"
    binding = _binding(p)
    receipt = json.loads(severity._json_bytes(receipt_path, 262_144))
    rows = receipt["files"]
    check(
        receipt["panel"] == panel
        and receipt["binding"] == binding
        and [row["url"] for row in rows] == list(expected),
        f"archive receipt differs for {panel}",
    )
    files = {}
    for row in rows:
        url = row["url"]
        path = store.safe_path(expected[url])
        arch._verify(path, row, url)
        files[url] = path, row
    return files


def fetch(p, panel):
    """Retain one panel and publish its receipt after validation of full coverage."""
    binding = _binding(p)
    expected = {url: store.safe_path(path) for url, path in sources(p, panel).items()}
    manifest = store.safe_path(ROOT / f"archives-{panel}.json")
    if manifest.exists():
        return inventory(p, panel)

    own_folder = store.safe_path(ROOT / "public")
    local = {}
    for url, path in expected.items():
        if path.parent != own_folder:
            local[url] = arch._entry(path, url)
            _spot(path, path.stem[-7:])

    remote = set(expected) - local.keys()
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
                period = path.stem.rsplit("-1m-", 1)[1]
                _spot(path, period)
                rows.append(row)
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"{panel} archive unavailable at {url}: {error}"
                ) from error
    finally:
        api.close()
    check(_binding(p) == binding, "archive seal changed during retrieval")
    store.publish_file(
        manifest,
        data=store.encode({"panel": panel, "binding": binding, "files": rows}),
    )
    return inventory(p, panel)


def _spot(path, period):
    month = period[:7]
    daily = len(period) == 10
    count = MINUTES_PER_DAY if daily else arch.flow.size(month)
    start = (int(period[-2:]) - 1) * MINUTES_PER_DAY if daily else 0
    try:
        rows = arch._load(path, False)
        severity._complete(rows, period, count)
        close, tape = arch._spot(rows, month)
        close = close[start : start + count]
        tape = tape[start : start + count]
        check(
            close.shape == (count,)
            and tape.shape == (count, 3)
            and np.isfinite(close).all()
            and (close > 0).all()
            and np.isfinite(tape).all(),
            "invalid price or tape coverage",
        )
        return close, tape
    except (BadZipFile, OSError, ValueError) as error:
        raise ValueError(f"invalid spot archive {path.name}: {error}") from error


def _asset_files(p, panel, files, unit):
    expected = sources(p, panel)
    allowed_units = CROSS_MONTHS if panel == "cross" else (RECENT_DAYS[-1],)
    check(unit in allowed_units, f"undeclared {panel} unit: {unit}")
    periods = (unit,) if panel == "cross" else RECENT_DAYS
    for symbol in p["assets"]:
        parts = []
        for period in periods:
            url = _url(symbol, period)
            check(url in files, f"missing declared archive: {url}")
            path, row = files[url]
            path = store.safe_path(path)
            check(path == store.safe_path(expected[url]), f"unexpected path for {url}")
            arch._verify(path, row, url)
            parts.append((path, period))
        yield parts


def read(p, panel, files, unit):
    """Return minute closes and quote/taker/trade-count tape in frozen order."""
    bars, tape = [], []
    for parts in _asset_files(p, panel, files, unit):
        closes, trades = zip(*(_spot(path, period) for path, period in parts))
        bars.append(np.concatenate(closes))
        tape.append(np.concatenate(trades))
    return np.column_stack(bars), np.stack(tape, axis=1)


def independent_closes(p, panel, files, unit):
    """Rebuild raw minute closes without using the primary candle parser."""
    return np.column_stack(
        [
            np.concatenate(
                [
                    ledger._minute_closes(path, path.stem, period)
                    for path, period in parts
                ]
            )
            for parts in _asset_files(p, panel, files, unit)
        ]
    )
