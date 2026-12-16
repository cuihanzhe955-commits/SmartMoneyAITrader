"""Read-only public observations and verified daily history for the spot desk."""

import itertools
import json
import math
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

from scripts.spot_demo_market import ANCHOR, DAY, SPAN, SYMBOLS, digest, validate_daily
from scripts.spot_demo_tape import GRACE, HORIZON, INTERVAL

_OBSERVED = """
    typeof(time) = 'integer' AND time BETWEEN 0 AND :now
    AND typeof(event) = 'integer' AND event BETWEEN 0 AND time
    AND mid > 0 AND mid <= 1.7976931348623157e308
"""
_SCORED = f"""
    status = 'scored' AND typeof(at) = 'integer'
    AND at BETWEEN time + {HORIZON} AND min(:now, time + {HORIZON + GRACE})
    AND typeof(future_event) = 'integer' AND future_event BETWEEN time + {HORIZON} AND at
    AND abs(actual) <= 1.7976931348623157e308 AND typeof(actual) = 'real'
"""


def _checked(path, kind):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    hard_link = stat.S_ISREG(info.st_mode) and info.st_nlink > 1
    if not kind(info.st_mode) or reparse or hard_link:
        raise ValueError(f"Unsafe public history path: {path.name}")
    return info


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _companions(db):
    wal = _checked(db.with_name(db.name + "-wal"), stat.S_ISREG)
    shm = _checked(db.with_name(db.name + "-shm"), stat.S_ISREG)
    _checked(db.with_name(db.name + "-journal"), stat.S_ISREG)
    if (wal is None) != (shm is None):
        raise sqlite3.OperationalError("Public history WAL companions are incomplete")
    return wal is not None


def _empty():
    return {
        "points": [],
        "daily": [],
        "candles": [],
        "evaluated": 0,
        "directions": 0,
        "mae": None,
        "base_mae": None,
        "hit": None,
        "missing": 0,
        "trained": 0,
        "last_event": None,
        "last_score": None,
        "breaks": 0,
    }


class History:
    """Read the spot demo root. Unavailable files are empty; corrupt inputs raise."""

    def __init__(self, root):
        self.root = Path(os.path.abspath(root))
        self._daily_cache = {}

    def read(self, symbol: str, now_ms: int) -> dict:
        if symbol not in SYMBOLS:
            raise ValueError("Unknown public history symbol")
        if type(now_ms) is not int or not 0 <= now_ms < 2**63 - HORIZON - GRACE:
            raise ValueError("Invalid public history cutoff")

        result = _empty()
        for directory in (*reversed(self.root.parents), self.root):
            if _checked(directory, stat.S_ISDIR) is None:
                self._daily_cache = {}
                return result
        self._read_tape(symbol, now_ms, result)
        candles = self._read_daily(symbol, now_ms)
        result["candles"] = candles
        result["daily"] = [[row[0], row[4]] for row in candles]
        return result

    def _read_tape(self, symbol, now, result):
        path = self.root / "public-5m.sqlite3"
        info = _checked(path, stat.S_ISREG)
        if info is None or not info.st_size:
            return

        immutable = False
        if not _companions(path):
            # SQLite otherwise creates WAL companions when opening an idle WAL database.
            with path.open("rb") as file:
                immutable = file.read(20)[18:20] == b"\x02\x02"
        uri = path.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
        with closing(sqlite3.connect(uri, uri=True, timeout=0.075)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            start = max(0, now - SPAN)
            params = {
                "symbol": symbol,
                "now": now,
                "start": start,
                "start_slot": start // INTERVAL,
                "end_slot": now // INTERVAL,
            }
            result["last_event"], result["last_score"], result["trained"] = db.execute(
                f"""
                SELECT max(event), max(at) FILTER (WHERE {_SCORED}),
                       count(*) FILTER (WHERE {_SCORED})
                FROM obs WHERE sym = :symbol AND {_OBSERVED}
            """,
                params,
            ).fetchone()
            rows = db.execute(
                f"""
                SELECT time, mid, status, ({_SCORED}) AS scored, predicted, actual, error
                FROM obs WHERE sym = :symbol AND slot BETWEEN :start_slot AND :end_slot
                    AND {_OBSERVED} AND time >= :start
                ORDER BY time
            """,
                params,
            ).fetchall()

        if immutable:
            after = _checked(path, stat.S_ISREG)
            if after is None or _signature(info) != _signature(after) or _companions(path):
                raise sqlite3.OperationalError("Public history changed while opening its checkpoint")

        points = [[time, mid] for time, mid, *_ in rows]
        result["points"] = points
        result["breaks"] = sum(
            b[0] // INTERVAL - a[0] // INTERVAL > 1 for a, b in itertools.pairwise(points)
        )
        result["missing"] = sum(
            status == "missed" and time + HORIZON + GRACE < now for time, _, status, *_ in rows
        )
        errors = [
            (predicted, actual, error)
            for _, _, _, scored, predicted, actual, error in rows
            if scored
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in (predicted, error))
        ]
        if errors:
            n = len(errors)
            directions = [((p > 0) == (a > 0)) for p, a, _ in errors if p and a]
            result.update(
                evaluated=n,
                directions=len(directions),
                mae=math.fsum(abs(e) / n for _, _, e in errors),
                base_mae=math.fsum(abs(a) / n for _, a, _ in errors),
                hit=sum(directions) / len(directions) if directions else None,
            )

    def _read_daily(self, symbol, now):
        public = self.root / "public"
        folder = public / "days"
        if _checked(public, stat.S_ISDIR) is None or _checked(folder, stat.S_ISDIR) is None:
            self._daily_cache = {}
            return []

        day, previous = ANCHOR, "binance-spot-1d/v1"
        candles, cache = [], {}
        for path in sorted(folder.glob("*.json")):
            info = _checked(path, stat.S_ISREG)
            if info is None or info.st_size > 64000 or not path.name.startswith(f"{day}_"):
                raise ValueError("Broken public daily archive sequence")
            key = (_signature(info), day, previous)
            entry = self._daily_cache.get(path)
            if entry is None or entry[0] != key:
                with path.open("rb") as file:
                    raw = file.read(64001)
                    opened = _signature(os.fstat(file.fileno()))
                after = _checked(path, stat.S_ISREG)
                # Windows can report a different ctime through a handle than through its path.
                if (
                    len(raw) != info.st_size
                    or opened[:4] != key[0][:4]
                    or after is None
                    or _signature(after) != key[0]
                ):
                    raise ValueError("Public daily archive changed during read")
                checksum = digest(raw)
                if path.name != f"{day}_{checksum}.json":
                    raise ValueError("Public daily archive digest mismatch")
                obj = json.loads(raw)
                if not isinstance(obj, dict) or not isinstance(obj.get("data"), dict):
                    raise ValueError("Invalid public daily archive data")
                validate_daily(obj, day, previous)
                # Binance kline fields 5 and 7 are base volume and quote turnover, respectively.
                daily = {
                    s: (row[6], *(float(row[i]) for i in (1, 2, 3, 4, 7)))
                    for s, row in obj["data"].items()
                }
                entry = key, checksum, obj["verified_ms"], daily
            cache[path] = entry
            _, previous, verified_ms, daily = entry
            if verified_ms <= now:
                candles.append(list(daily[symbol]))
            day += DAY
        self._daily_cache = cache
        return candles[-30:]
