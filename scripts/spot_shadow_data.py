"""Causal features for the isolated five-minute challenger. No account or trade calls."""

from __future__ import annotations

import calendar
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sqlite3
import time
import zipfile
from contextlib import closing
from datetime import datetime, timezone

import numpy as np

ROOT = Path("artifacts/dec14-shadow-tcn-v1")
TAPE = Path("artifacts/spot-demo-v1/public-5m.sqlite3")
ARCHIVES = Path("artifacts/dec01-profitability/market")
MINUTE = 60_000
WIDTH = 16
FIELDS = "sym,slot,time,event,bid,ask,mid,x,trained,predicted,src"


def ms():
    return time.time_ns() // 1_000_000


def check(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(path):
    with Path(path).open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def save(path, obj):
    path = Path(path)
    content = encode(obj)
    with path.open("xb") as fd:
        fd.write(content)
    return hashlib.sha256(content).hexdigest()


def plan():
    p = json.loads((ROOT / "plan.json").read_bytes())
    check(
        p["version"] == "spot-shadow-tcn/1"
        and p["authority"] == "offline-paper-only"
        and p["no_switch"]
        and p["model"]["lookback"] == WIDTH,
        "wrong study",
    )
    check(
        p["l1_from"]
        < p["l1_split"]
        < p["l1_end"]
        < p["locked_at"]
        < p["future_from"]
        < p["entry_before"]
        < p["future_before"]
        <= p["source_capture"]["cutoff"],
        "bad split",
    )
    check(set(p["training_months"]).isdisjoint(p["reuse_diagnostic"]), "overlap")
    return p


def candles(path, entry, month):
    """Only return closes. No estimated depth, aggressor flow or fees from bars."""
    check(
        not path.is_symlink()
        and len(entry["sha256"]) == 64
        and path.stat().st_size == entry["bytes"]
        and digest(path) == entry["sha256"],
        "archive digest",
    )
    year, mon = map(int, month.split("-"))
    n = calendar.monthrange(year, mon)[1] * 1440
    start = int(datetime(year, mon, 1, tzinfo=timezone.utc).timestamp()) * 1000
    with zipfile.ZipFile(path) as zf:
        members = zf.infolist()
        check(
            len(members) == 1
            and members[0].filename == path.stem + ".csv"
            and members[0].file_size < 18_000_000,
            "archive shape",
        )
        with zf.open(members[0]) as fd:
            rows = np.loadtxt(fd, delimiter=",", comments=None, dtype=np.float64)
    check(rows.shape == (n, 12) and np.isfinite(rows).all(), "missing or corrupt candles")
    valid = (rows[:, 0] == start + np.arange(n) * MINUTE) & (rows[:, 6] == rows[:, 0] + MINUTE - 1)
    valid &= (rows[:, 3] > 0) & (rows[:, 3] <= np.minimum(rows[:, 1], rows[:, 4]))
    valid &= (np.maximum(rows[:, 1], rows[:, 4]) <= rows[:, 2]) & (rows[:, 5] >= 0)
    check(valid.all(), "untrusted candle timestamp or prices")
    return rows[:, 4].copy()


def features(prices, btc, micro=None):
    """At t use own move to t and BTC move to t-1. Micro inputs are masked in pretraining."""
    check(len(prices) == len(btc) and len(prices) >= WIDTH + 2, "short history")
    r = np.diff(np.log(prices))[1:] * 1000.0
    b = np.diff(np.log(btc))[:-1] * 1000.0
    out = np.zeros((len(r), 8), dtype=np.float32)
    out[:, 0] = np.clip(r, -6, 6)
    out[:, 1] = np.abs(out[:, 0])
    out[:, 2] = np.clip(b, -6, 6)
    out[:, 3] = np.clip(r - b, -6, 6)
    if micro is not None:
        out[:, 4:7] = np.array(micro)[2:, 1:4]
        out[:, 7] = 1
    check(np.isfinite(out).all(), "nonfinite features")
    return out


def month_panel(folder, month, assets, by_url):
    close = {}
    for sym in assets:
        name = f"{sym}-1m-{month}.zip"
        url = f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1m/{name}"
        check(url in by_url, "missing verified spot archive")
        close[sym] = candles(folder / name, by_url[url], month)
    arms = []
    for sym in assets:
        p = close[sym]
        arr = features(p, close["BTCUSDT"])
        y = np.full((len(arr), 1), np.nan, dtype=np.float32)
        y[:-5, 0] = (p[7:] / p[2:-5] - 1) * 10_000
        arms.append(np.column_stack((arr, y)))
    return np.stack(arms)


def observations(start, stop, *, training=False, path=TAPE):
    check(not path.is_symlink() and path.is_file(), "missing tape")
    fields = FIELDS + (",status,at,future_event,actual,future_bid,future_ask" if training else "")
    sql = f"SELECT {fields} FROM obs WHERE time>=? AND time<? ORDER BY time,sym"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.35)) as db:
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql, (start, stop))]


def index_rows(rows, assets):
    indexed = {}
    for row in rows:
        key = row["sym"], row["slot"]
        check(key not in indexed and key[0] in assets, "duplicate or foreign tape row")
        check(
            all(type(row[k]) is int for k in ("slot", "time", "event"))
            and key[1] == row["time"] // MINUTE
            and 0 <= row["time"] - row["event"] <= 6000
            and row["src"] in ("REST", "WebSocket"),
            "stale source quote",
        )
        check(
            all(
                isinstance(row[k], Real) and not isinstance(row[k], bool) and math.isfinite(row[k])
                for k in ("bid", "ask", "mid")
            )
            and 0 < row["bid"] < row["ask"]
            and row["mid"] == (row["bid"] + row["ask"]) / 2,
            "invalid book",
        )
        x = json.loads(row["x"])
        check(
            isinstance(x, list)
            and len(x) == 5
            and x[0] == 1
            and all(type(v) in (int, float) and math.isfinite(v) and abs(v) <= 1 for v in x),
            "invalid tape feature",
        )
        indexed[key] = {**row, "vector": x}
    return indexed


def context(indexed, symbol, slot):
    """Strict slot continuity. No padding over pauses or sparse markets."""
    group = range(slot - WIDTH - 1, slot + 1)
    try:
        asset = [indexed[symbol, k] for k in group]
        # No access to the current BTC bar. The final padding is discarded by features().
        btc = [indexed["BTCUSDT", k] for k in group[:-1]]
    except KeyError:
        return None
    if any(not 0 < b["time"] - a["time"] <= 100_000 for a, b in zip(asset, asset[1:])):
        return None
    if any(not 0 < a["time"] - b["time"] <= 100_000 for a, b in zip(asset[1:], btc)):
        return None
    return features(
        [a["mid"] for a in asset], [b["mid"] for b in btc] + [btc[-1]["mid"]], [a["vector"] for a in asset]
    )


def phase(row, split, end):
    if row["status"] != "scored":
        return None
    t, t1, event = row["time"], row["at"], row["future_event"]
    check(t + 300_000 <= event <= t1 <= t + 320_000, "invalid forecast horizon")
    check(
        all(math.isfinite(row[k]) for k in ("future_bid", "future_ask", "actual", "mid"))
        and 0 < row["future_bid"] < row["future_ask"]
        and math.isclose(
            row["actual"],
            (row["future_bid"] + row["future_ask"]) / (2 * row["mid"]) - 1,
            rel_tol=0,
            abs_tol=1e-12,
        ),
        "outcome mismatch",
    )
    if t1 < split:
        return "adapt"
    return "calibration" if split <= t and t1 < end else None


def prepare(stage="stage"):
    p = plan()
    check(
        stage.startswith("stage") and stage.replace("-", "").isalnum() and stage.isascii(),
        "invalid stage name",
    )
    target = ROOT / stage
    target.mkdir(exist_ok=True)
    check(not target.is_symlink() and not any(target.iterdir()), "preserve prior features")
    manifest = ARCHIVES / "data-manifest.json"
    check(digest(manifest) == p["minute_hash"], "unregistered archives")
    entries = json.loads(manifest.read_bytes())
    by_url = {x["url"]: x for x in entries}
    check(len(by_url) == len(entries), "duplicate archives")
    receipt = {"plan": digest(ROOT / "plan.json"), "source": digest(__file__), "files": {}, "months": {}}
    for m in p["training_months"] + p["reuse_diagnostic"]:
        data = month_panel(ARCHIVES, m, p["pretrain_assets"], by_url)
        output = target / (m + ".npy")
        with output.open("xb") as f:
            np.save(f, data, allow_pickle=False)
        receipt["files"][output.name] = digest(output)
        receipt["months"][m] = int(data.shape[0] * (data.shape[1] - WIDTH + 1 - 5))
        print(m, receipt["months"][m], flush=True)
    raw = observations(p["l1_from"], p["l1_end"], training=True)
    idx = index_rows(raw, p["assets"])
    receipt["tape_sha"] = hashlib.sha256(encode(raw)).hexdigest()
    receipt["rows"] = len(raw)
    grouped = {"adapt": [], "calibration": []}
    for key, row in idx.items():
        stage = phase(row, p["l1_split"], p["l1_end"])
        if stage is None:
            continue
        x = context(idx, *key)
        if x is not None:
            grouped[stage].append((x, row["actual"] * 1e4, row["time"], row["at"]))
    for k, items in grouped.items():
        check(len(items) >= 200, "too few complete microstructure windows")
        x, y, ts, at = zip(*items)
        output = target / (k + ".npz")
        with output.open("xb") as f:
            np.savez(f, x=np.stack(x), y=np.array(y, np.float32), ts=ts, at=at)
        receipt["files"][output.name] = digest(output)
        receipt[k] = dict(n=len(items), earliest=min(ts), last_label=max(at))
        print(k, receipt[k], flush=True)
    check(receipt["adapt"]["last_label"] < receipt["calibration"]["earliest"], "target overlap")
    save(target / "receipt.json", receipt)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="stage")
    prepare(parser.parse_args().stage)
