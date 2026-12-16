"""Public historical spot day/month archives supplied in the training-only inbox."""
from __future__ import annotations

import calendar
import csv
from datetime import date, datetime, timezone
from io import BytesIO, TextIOWrapper
import re
from zipfile import BadZipFile, ZipFile

from scripts.research_weekly_spot import DAY, parse_bar
from scripts.weekly_budget_data import Candle
from scripts.weekly_learning_data import Panel, ROOT
from scripts.weekly_learning_store import digest, encode, HEX

INBOX = ROOT / "training-inbox"
LIMIT = 1_048_576
PATTERN = re.compile(r"([A-Z0-9]+USDT)-1d-(\d{4}-\d{2}(?:-\d{2})?)\.zip")


class Incomplete(ValueError):
    """Wait for a complete set of data, do not pretend there was no trade."""


def plain(path, root, limit):
    if (path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve()
            or path.stat().st_nlink != 1 or path.stat().st_size > limit):
        raise ValueError(f"Not a regular bounded local file: {path.name}")
    with path.open("rb") as f:
        raw = f.read(limit+1)
    if not raw or len(raw) > limit:
        raise ValueError(f"Empty or oversized: {path.name}")
    return raw


def read_archive(root, name, earliest, available):
    """Validate one immutable byte snapshot including time coverage and OHLC consistency."""
    match = PATTERN.fullmatch(name)
    if match is None:
        raise ValueError("Expected an official spot 1d archive filename")
    symbol, period = match.groups()
    first = date.fromisoformat(period if len(period) == 10 else period+"-01")
    count = 1 if len(period) == 10 else calendar.monthrange(first.year, first.month)[1]
    if first < earliest or first+count*DAY > available:
        raise ValueError(f"Overlapping or unclosed period: {period}")
    path, check = root/name, root/(name+".CHECKSUM")
    if not path.is_file() or not check.is_file():
        raise Incomplete(f"Waiting for {name} and .CHECKSUM")
    claim, label = plain(check, root, 512).decode("ascii").split()
    raw = plain(path, root, LIMIT)
    fingerprint = digest(raw)
    if not HEX.fullmatch(claim.lower()) or claim.lower() != fingerprint or label.lstrip("*") != name:
        raise ValueError(f"Checksum mismatch: {name}")
    try:
        with ZipFile(BytesIO(raw)) as z:
            files = z.infolist()
            if (len(files) != 1 or files[0].filename != name[:-4]+".csv"
                    or files[0].file_size > LIMIT or files[0].flag_bits & 1):
                raise ValueError(f"Unexpected CSV container: {name}")
            with z.open(files[0]) as f:
                content = f.read(LIMIT+1)
    except BadZipFile as exc:
        raise ValueError(f"Invalid archive: {name}") from exc
    if len(content) > LIMIT:
        raise ValueError("Oversized CSV")
    lines = csv.reader(TextIOWrapper(BytesIO(content), encoding="utf-8-sig"))
    bars = {}
    for i, row in enumerate(lines):
        if i == 0 and row and row[0] in ("open_time", "openTime"):
            continue
        if len(row) != 12:
            raise ValueError(f"Expected 12 kline fields: {name}")
        ended, b = parse_bar(row)
        if ended != first+(len(bars)+1)*DAY:
            raise ValueError(f"Noncontinuous or misplaced bars: {name}")
        bars[ended] = Candle(b.high, b.low, b.close, b.quote, b.trades, float(row[1]))
    if len(bars) != count:
        raise ValueError(f"Incomplete period: {name}")
    return symbol, bars, fingerprint


def intake(base, manifest_sha, *, root=INBOX, available=None):
    """No glob outside this dedicated folder. New bytes never modify the old panel."""
    today = datetime.now(timezone.utc).date()
    available = min(available, today) if available else today
    if available < base.end or any(max(v) != base.end for v in base.tape.values()):
        raise ValueError("Mismatched archive calendar")
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        raise ValueError("Training inbox must be a real directory")
    additions = {s: {} for s in base.tape}
    evidence = {}
    if root.exists():
        names = {p.name.removesuffix(".CHECKSUM") for p in root.iterdir()
                 if p.name.lower().endswith((".zip", ".checksum"))}
        for name in sorted(names):
            match = PATTERN.fullmatch(name)
            if not match or match.group(1) not in additions:
                raise ValueError(f"Unregistered research input: {name}")
            s, bars, fingerprint = read_archive(root, name, base.end, available)
            if additions[s].keys() & bars.keys():
                raise ValueError(f"Overlapping day/month inputs: {name}")
            additions[s].update(bars)
            evidence[name] = fingerprint
    end = max(max(rows, default=base.end) for rows in additions.values())
    chain = {base.end: manifest_sha}
    d = base.end
    while d < end:
        d += DAY
        absent = [s for s, bars in additions.items() if d not in bars]
        if absent:
            raise Incomplete(f"Waiting for {d-DAY}: {len(absent)} missing ({', '.join(absent[:3])})")
        daily = [[s, vars(additions[s][d])] for s in sorted(additions)]
        chain[d] = digest(encode([chain[d-DAY], str(d), daily]))
    tape = {s: bars | additions[s] for s, bars in base.tape.items()}
    return Panel(tape, base.groups), chain, evidence
