"""Load the frozen ranking panel from previously acquired local spot archives."""

from datetime import date
import json
from pathlib import Path

from scripts.weekly_budget_data import Candle
from scripts.research_weekly_spot import verified_bars, read_rows, sha, DAY

ROOT = Path("artifacts/dec12-weekly-rank-dev")
LOCK = "46d49178be2eb1d725d4752dfc288f9d5eb18eafb340dce9dbcf9d9c97547989"

RISK = ROOT.parent / "dec12-weekly-risk-budget" / "market"
FOREST = ROOT.parent / "dec12-weekly-forest" / "transfer"
PAYOFF = ROOT.parent / "dec12-weekly-payoff" / "market"
SPOT = ROOT.parent / "dec12-weekly-spot"
GROUP_SOURCES = ((RISK,), (RISK,), (FOREST,), (PAYOFF,))
SPOT_SOURCES = (SPOT / "market", SPOT / "calendar")


def plan():
    raw = (ROOT / "protocol.json").read_bytes()
    if sha(raw) != LOCK:
        raise ValueError("Ranking protocol digest mismatch")
    spec = json.loads(raw)
    for name, digest in spec["pinned"].items():
        if sha(Path(name).read_bytes()) != digest:
            raise ValueError(f"Pinned input digest mismatch: {name}")
    return spec


def next_month(day):
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def archive_path(name, folders):
    paths = [folder / name for folder in folders]
    found = [path for path in paths if path.exists()]
    if len(found) != 1:
        raise ValueError(f"Expected one local archive for {name}, found {len(found)} in {folders}")
    return found[0]


def read(spec):
    first_period, last_period = spec["history"]
    final_month = date.fromisoformat(f"{last_period}-01")
    final_end = next_month(final_month)
    tape = {}
    manifest = []
    for group, group_folders in zip(spec["groups"], GROUP_SOURCES, strict=True):
        for symbol in group:
            if symbol in tape:
                raise ValueError(f"Duplicate ticker: {symbol}")
            folders = SPOT_SOURCES if symbol in ("BTCUSDT", "ETHUSDT") else group_folders
            first = spec["later"].get(symbol, first_period)
            month = date.fromisoformat(f"{first}-01")
            expected_end = month + DAY
            candles = {}
            while month <= final_month:
                period = month.isoformat()[:7]
                path = archive_path(f"{symbol}-1d-{period}.zip", folders)
                claim, _ = path.with_suffix(".zip.CHECKSUM").read_text("ascii").split()
                digest = claim.lower()
                bars = verified_bars(path, symbol, period, digest)
                for (end, bar), row in zip(bars.items(), read_rows(path), strict=True):
                    if end != expected_end:
                        raise ValueError(f"{path}: expected end date {expected_end}, got {end}")
                    candles[end] = Candle(
                        bar.high, bar.low, bar.close, bar.quote, bar.trades, float(row[1])
                    )
                    expected_end += DAY
                manifest.append({
                    "symbol": symbol,
                    "month": period,
                    "file": path.as_posix(),
                    "sha256": digest,
                    "days": len(bars),
                })
                month = next_month(month)
            if not candles or expected_end != final_end + DAY:
                raise ValueError(f"Incomplete panel calendar: {symbol}")
            tape[symbol] = candles
    return tape, manifest
