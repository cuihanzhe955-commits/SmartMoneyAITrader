"""Bounded, public-GET-only Spot Demo observer. Never opens a private API session."""

import argparse
import hashlib
import http.client
import json
import os
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

from scripts import spot_demo_feedback as fb
from scripts.spot_demo_feedback_panel import publish, summarize
from scripts.spot_demo_market import BASE, SYMBOLS
from scripts.spot_demo_quotes import parse_tickers
from scripts.spot_demo_time import ExchangeTime

OUT = Path("artifacts/spot-demo-feedback-v1")
HOST = "demo-api.binance.com"
PATH = "/api/v3/ticker/24hr?" + urlencode({"symbols": json.dumps(SYMBOLS, separators=(",", ":"))})
INTERVAL_S = 6
MAX_RESPONSE = 256_000


class Inactive(RuntimeError):
    """No proof of a current, healthy, single Demo account."""


class StopCapture(RuntimeError):
    """Do not retry blocked or invalid HTTP requests."""


def readonly(path):
    if not path.is_file() or path.is_symlink():
        raise Inactive("missing input")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.25)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def health(root, now):
    status = json.loads((root / "status.json").read_bytes())
    service = status.get("demo_service") or {}
    if status.get("running") is not True or service.get("phase") in ("paused", "closed", "fault", "idle"):
        raise StopCapture("inactive")
    checks = (
        (status.get("ts"), 20_000),
        (service.get("last_step"), 30_000),
        (service.get("last_check"), 90_000),
    )
    if service.get("phase") != "running" or not all(
        type(t) is int and -1_000 <= now - t <= limit for t, limit in checks
    ):
        raise Inactive("stale")
    return status["pid"], service["last_check"]


def account_fee(root, now):
    # The journal stores a conservative floor for a cycle. Never export the
    # account hash, wallet balance, orders or credentials into the learning set.
    with closing(readonly(root / "simulated.sqlite3")) as db:
        rows = db.execute(
            """
            SELECT json_extract(details,'$.fee') AS fee FROM cycles
            WHERE owner GLOB 'demo.*' AND started<=? AND deadline>?
              AND NOT EXISTS(SELECT 1 FROM intents WHERE owner GLOB 'demo.*' AND evidence IS NULL)
        """,
            (now, now),
        ).fetchall()
    if len(rows) != 1:
        raise Inactive("unverified cycle")
    fee = float(rows[0]["fee"])
    if not fb.MIN_FEE <= fee < 0.1:
        raise Inactive("invalid fee")
    return fee


def forecasts(root, now):
    with closing(readonly(root / "public-5m.sqlite3")) as db:
        rows = db.execute(
            """
            SELECT sym,slot,time,event,trained,predicted FROM obs
             WHERE status='pending' AND time BETWEEN ? AND ? AND predicted IS NOT NULL
               AND src IN ('REST','WebSocket') AND at IS NULL AND future_event IS NULL
             ORDER BY sym,time
        """,
            (now - fb.ENTRY_LAG, now),
        ).fetchall()
    return {
        row["sym"]: {k: row[k] for k in ("slot", "time", "event", "trained", "predicted")}
        for row in rows
        if row["sym"] in SYMBOLS
    }


def public_books():
    with closing(http.client.HTTPSConnection(HOST, timeout=4)) as connection:
        connection.request("GET", PATH)
        response = connection.getresponse()
        if response.status != 200:
            if 500 <= response.status < 600:
                raise OSError("unavailable")
            raise StopCapture("http_" + str(response.status))
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise StopCapture("oversize")
    return json.loads(raw)


def books(rows, seen):
    # Stale symbols are missing evidence for that symbol only. Duplicate or
    # unsolicited identities invalidate the batch; never pick a preferred quote.
    if not isinstance(rows, list) or len(rows) > len(SYMBOLS):
        raise ValueError("shape")
    result, present = {}, set()
    for row in rows:
        s = row.get("symbol") if isinstance(row, dict) else None
        if s not in SYMBOLS or s in present:
            raise ValueError("symbol")
        present.add(s)
        try:
            q = parse_tickers([row], [s], seen, max_age_ms=fb.QUOTE_AGE)[s]
        except ValueError:
            continue
        if q["ts"] <= seen:
            result[s] = {key: q[key] for key in ("bid", "ask", "bid_qty", "ask_qty", "quote_volume", "ts")}
    return result


def frame(clock, root, pid, cutoff, fetch=public_books):
    now = clock.now()
    current, last_check = health(root, now)
    if current != pid:
        raise StopCapture("owner_changed")
    fee = account_fee(root, now)
    source = forecasts(root, now) if now < cutoff else {}
    requested = clock.now()
    if not clock.ready():
        raise Inactive("clock")
    response = fetch()
    seen = clock.now()
    if not clock.ready() or not 0 <= seen - requested <= fb.QUOTE_AGE:
        raise Inactive("clock")
    if health(root, seen)[0] != pid:
        raise StopCapture("owner_changed")
    if seen >= cutoff:
        source = {}
    return {
        "requested": requested,
        "seen": seen,
        "fee": fee,
        "forecasts": source,
        "books": books(response, seen),
        "last_check": last_check,
    }


def put(out, value):
    out.write(json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n")
    out.flush()
    os.fsync(out.fileno())


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(start, minutes):
    return {
        "version": fb.VERSION,
        "begin": start,
        "cutoff": start + minutes * fb.INTERVAL,
        "host": HOST,
        "symbols": SYMBOLS,
        "entry_lag": fb.ENTRY_LAG,
        "horizon": fb.HORIZON,
        "grace": fb.GRACE,
        "ttl": fb.QUOTE_AGE,
        "min_fee": fb.MIN_FEE,
        "slip": fb.SLIPPAGE,
        "notional": fb.NOTIONAL,
        "ridge": fb.RIDGE,
        "cadence_s": INTERVAL_S,
        "code": fingerprint(fb.__file__),
        "observer": fingerprint(__file__),
    }


def capture(minutes):
    if type(minutes) is not int or not 1 <= minutes <= 360:
        raise ValueError("bounded study requires 1 to 360 minutes")
    clock = ExchangeTime()
    if not clock.refresh():
        raise Inactive("clock")
    start = clock.now()
    pid, _ = health(BASE, start)
    account_fee(BASE, start)
    spec = manifest(start, minutes)
    cutoff = spec["cutoff"]
    if OUT.is_symlink() or OUT.parent.is_symlink():
        raise Inactive("path")
    folder = OUT / str(start)
    folder.mkdir(parents=True, exist_ok=False)
    print("capture", folder.as_posix(), "minutes", minutes, flush=True)
    study, counters = fb.Study(), Counter()
    refresh = time.monotonic() + 600
    end = time.monotonic() + minutes * 60 + (fb.HORIZON + fb.GRACE) / 1000 + 30
    stop = None
    errors = 0

    def panel(phase, stamp):
        try:
            publish(OUT, summarize(study, start, stamp, phase))
        except OSError:
            counters["panel_skipped"] += 1

    with (folder / "frames.jsonl").open("x", encoding="utf8", newline="\n") as out:
        put(out, {"spec": spec})
        while time.monotonic() < end:
            tick = time.monotonic()
            try:
                if tick >= refresh or not clock.ready():
                    if not clock.refresh():
                        raise Inactive("clock")
                    refresh = time.monotonic() + 600
                data = frame(clock, BASE, pid, cutoff)
                issued = study.step(data)
                put(out, {"frame": data, "issued": issued})
                panel("collecting", data["seen"])
                counters["frames"] += 1
                errors = 0
                if data["seen"] >= cutoff and not study.pending:
                    break
            except StopCapture as exc:
                stop = str(exc)
                break
            except (Inactive, OSError, ValueError, sqlite3.Error, http.client.HTTPException) as exc:
                # Never include exception text or server bodies in evidence.
                name = type(exc).__name__
                counters[name] += 1
                errors += 1
                put(out, {"gap": name, "at": clock.now()})
                if errors >= 6:
                    stop = "consecutive_gaps"
                    break
            time.sleep(max(0, tick + INTERVAL_S - time.monotonic()))
        else:
            stop = "bounded_end"
        result = {
            "counts": counters,
            "learning": study.counts,
            "pending": len(study.pending),
            "stopped": stop,
            "at": clock.now(),
        }
        put(out, {"end": result})
        complete = stop is None and not study.pending and study.outcomes
        panel("complete" if complete else "interrupted", result["at"])
    print(json.dumps(result), flush=True)
    return int(stop is not None or bool(study.pending) or not study.outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只读币安 Demo 五分钟独立观察，结束后排空待评分预测")
    parser.add_argument("--minutes", type=int, default=120)
    raise SystemExit(capture(parser.parse_args().minutes))
