"""Collect the frozen Binance spot files for the severity experiment."""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_tail_data as data

ROOT = Path("artifacts/dec15-severity-v1")
RECENT_ASSETS = (
    "BCHUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "DOTUSDT",
    "ETHUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "UNIUSDT",
)
CROSS_MONTHS = tuple(f"2026-{month:02d}" for month in range(1, 12))
RECENT_DAYS = tuple(f"2026-12-{day:02d}" for day in range(1, 14))
PANELS = ("cross", "recent")
MINUTES_PER_DAY = 1440
MINUTE_US = 60_000_000
arch = data.arch
check = store.require


def _panels(p, panel):
    cohorts = p["panels"]
    check(set(cohorts) == set(PANELS), "unexpected archive panels")
    cross = cohorts["cross"]["assets"]
    check(
        len(cross) == len(set(cross)) == 8
        and (cross[2], cross[4]) == ("BTCUSDT", "ETHUSDT")
        and tuple(cohorts["cross"]["months"]) == CROSS_MONTHS
        and cohorts["cross"]["daily"] == []
        and tuple(cohorts["recent"]["assets"]) == RECENT_ASSETS
        and cohorts["recent"]["months"] == ["2026-12"]
        and tuple(cohorts["recent"]["daily"]) == RECENT_DAYS,
        "archive cohorts differ from the frozen spot panel",
    )
    check(panel is None or panel in PANELS, "unknown archive panel")
    return PANELS if panel is None else (panel,)


def _url(symbol, period):
    if len(period) == 7:
        return arch.ds.archive.archive_url(symbol, period)
    return f"{arch.ds.DAYBASE}{symbol}/1m/{symbol}-1m-{period}.zip"


def sources(p, panel=None):
    """Return exact official URLs and their fixed local paths."""
    files = {}
    for name in _panels(p, panel):
        cohort = p["panels"][name]
        for period in cohort["daily"] or cohort["months"]:
            for symbol in cohort["assets"]:
                url = _url(symbol, period)
                folder = ROOT / "public"
                if name == "cross" and symbol in ("BTCUSDT", "ETHUSDT"):
                    folder = (
                        arch.CONTEXT / "gpu2/four_hour/public"
                        if period <= "2026-03"
                        else Path("artifacts/dec14-amplitude-v2/public")
                    )
                files[url] = folder / url.rsplit("/", 1)[-1]
    return files


def _json_bytes(path, limit):
    path = store.safe_path(path)
    check(path.is_file(), f"required file missing: {path.name}")
    with path.open("rb") as stream:
        content = stream.read(limit + 1)
    check(0 < len(content) <= limit, f"invalid size: {path.name}")
    return content


def _binding(p):
    protocol = _json_bytes(ROOT / "protocol.json", 262_144)
    seal = _json_bytes(ROOT / "sealed.json", 262_144)
    check(p == json.loads(protocol), "archive plan differs from the frozen protocol")
    check(isinstance(json.loads(seal), dict), "invalid archive pre-retrieval seal")
    return {
        "protocol": store.sha(protocol),
        "seal": store.sha(seal),
        "code": store.digest(Path(__file__)),
    }


def _manifest(panel):
    return ROOT / f"archives-{panel}.json"


def inventory(p, panel=None):
    """Verify complete local ZIP/checksum pairs against their sealed panel receipts."""
    chosen = _panels(p, panel)
    binding = _binding(p)
    files = {}
    for name in chosen:
        expected = sources(p, name)
        receipt = json.loads(_json_bytes(_manifest(name), 262_144))
        rows = receipt["files"]
        check(
            receipt["binding"] == binding
            and receipt["panel"] == name
            and [row["url"] for row in rows] == list(expected),
            f"archive receipt differs for {name}",
        )
        for row in rows:
            url = row["url"]
            path = store.safe_path(expected[url])
            arch._verify(path, row, url)
            files[url] = path, row
    return files


def fetch(p, panel=None):
    """Retain official archive pairs and publish each panel only when complete."""
    for name in _panels(p, panel):
        binding = _binding(p)
        manifest = store.safe_path(_manifest(name))
        if manifest.exists():
            inventory(p, name)
            continue
        expected = {
            url: store.safe_path(path) for url, path in sources(p, name).items()
        }
        own_folder = store.safe_path(ROOT / "public")
        local = {
            url: arch._entry(path, url)
            for url, path in expected.items()
            if path.parent != own_folder
        }
        remote = set(expected) - local.keys()
        api = arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
        api.allow = remote | {url + ".CHECKSUM" for url in remote}
        rows = []
        try:
            for url, path in expected.items():
                try:
                    rows.append(
                        local[url] if url in local else arch._entry(path, url, api)
                    )
                except (OSError, arch.ds.Refusal) as error:
                    raise ValueError(
                        f"{name} archive unavailable at {url}: {error}"
                    ) from error
        finally:
            api.close()
        check(_binding(p) == binding, "archive seal changed during retrieval")
        store.publish_file(
            manifest,
            data=store.encode({"panel": name, "binding": binding, "files": rows}),
        )
    return inventory(p, panel)


def _complete(rows, period, minutes):
    day = date.fromisoformat(period if len(period) == 10 else period + "-01")
    start_us = (
        int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1_000_000
    )
    opens = start_us + np.arange(minutes, dtype=np.int64) * MINUTE_US
    check(
        rows.shape == (minutes, 12)
        and np.array_equal(rows[:, 0], opens)
        and np.array_equal(rows[:, 6], opens + MINUTE_US - 1),
        f"incomplete or off-grid spot minutes for {period}",
    )


def read(p, files, panel, month):
    """Load contiguous UTC minute closes and quote/taker/trade-count tape."""
    check(panel in PANELS, "unknown archive panel")
    expected = sources(p, panel)
    cohort = p["panels"][panel]
    check(month in cohort["months"], f"undeclared {panel} month: {month}")
    periods = cohort["daily"] or [month]
    daily = bool(cohort["daily"])
    count = MINUTES_PER_DAY if daily else arch.flow.size(month)
    bars, tape = [], []
    for symbol in cohort["assets"]:
        parts = []
        for period in periods:
            url = _url(symbol, period)
            check(url in files, f"missing declared archive: {url}")
            path, row = files[url]
            path = store.safe_path(path)
            check(path == store.safe_path(expected[url]), f"unexpected path for {url}")
            arch._verify(path, row, url)
            try:
                rows = arch._load(path, False)
                _complete(rows, period, count)
            except (BadZipFile, OSError, ValueError) as error:
                raise ValueError(
                    f"invalid spot archive {path.name}: {error}"
                ) from error
            parts.append(rows)
        combined = np.concatenate(parts) if daily else parts[0]
        need = count * len(periods)
        _complete(combined, month, need)
        close, trades = arch._spot(combined, month)
        close, trades = close[:need], trades[:need]
        check(
            close.shape == (need,)
            and trades.shape == (need, 3)
            and np.isfinite(close).all()
            and np.isfinite(trades).all(),
            f"invalid price or tape coverage for {symbol} {month}",
        )
        bars.append(close)
        tape.append(trades)
    return np.column_stack(bars), np.stack(tape, axis=1)
