"""Read-only historical price sources with a single pinned experiment destination."""
import json
import math
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from scripts.fetch_weekly_spot import acquire
from scripts.research_weekly_spot import DAY, load_history, sha

DIR = Path("artifacts/dec12-weekly-forest")
OLD = Path("artifacts/dec12-weekly-spot")
LOCK = "80ec56e6447e00ee8a5d5eb7f955fff62293bb49bcbffdddf3c99015ad6fd5c4"
TRANSFER = ("LTCUSDT", "BCHUSDT")
BTC = "BTC-USD"


def locked():
    b = (DIR/"protocol.json").read_bytes()
    if sha(b) != LOCK:
        raise ValueError("Protocol changed")
    spec = json.loads(b)
    for file, h in spec["baseline"].items():
        if sha(Path(file).read_bytes()) != h:
            raise ValueError(f"Source drift: {file}")
    return spec


def record(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Refusing to replace {path.name}")
    else:
        with path.open("xb") as f:
            f.write(payload)


def json_bytes(data):
    return (json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n").encode()


def bit_pages():
    for year in (2012, 2013, 2014, 2015):
        start = date(year, 1, 1) if year < 2015 else date(2015, 4, 1)
        end = date(year+1, 1, 1) if year < 2015 else date(2016, 7, 1)
        last = (end-date(1970, 1, 1)).days*86400 - 1
        url = f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=86400&limit={(end-start).days}&end={last}"
        yield f"btc-{year}.json", start, end, url


def get_bitstamp(url):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent":"SMAT-archive-study/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                if resp.status != 200 or resp.url != url:
                    raise ValueError("Unexpected archive response")
                raw = resp.read(1_000_001)
                if len(raw) > 1_000_000:
                    raise ValueError("Oversize OHLC response")
                return raw
        except urllib.error.HTTPError as exc:
            if attempt == 2 or exc.code not in (429, 500, 502, 503, 504):
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


@dataclass(frozen=True)
class StampBar:
    high: float
    low: float
    close: float
    quote: float
    turnover: float


def parse_bitstamp(raw, start, end):
    data = json.loads(raw)["data"]
    if data["pair"].replace("/", "").upper() != "BTCUSD":
        raise ValueError("Wrong market")
    seen, bars = set(), {}
    for row in data["ohlc"]:
        ts = int(row["timestamp"])
        day = date(1970, 1, 1) + (ts//86400)*DAY
        if ts % 86400 or day in seen or not start <= day < end:
            raise ValueError("Duplicate or wrong day")
        seen.add(day)
        o, h, l, c, v = [float(row[k]) for k in ("open", "high", "low", "close", "volume")]
        if 0 < l <= o <= h < math.inf and l <= c <= h and 0 < v*c < math.inf:
            bars[day + DAY] = StampBar(h, l, c, l*v, c*v)
    return bars


def monthly_jobs():
    return [(asset,date(year, month, 1)) for asset in TRANSFER for year in range(2021, 2027)
            for month in range(1, 13) if (2021,10) <= (year,month) <= (2026,9)]


def collect():
    spec = locked()
    directory = DIR/"transfer"
    directory.mkdir(exist_ok=True)
    for name, start, end, url in bit_pages():
        path = DIR/name
        receipt = path.with_suffix(".receipt.json")
        raw = path.read_bytes() if path.exists() else get_bitstamp(url)
        bars = parse_bitstamp(raw, start, end)
        if not bars:
            raise ValueError("Empty Bitstamp period")
        meta = dict(url=url, digest=sha(raw), days=len(bars), protocol=LOCK)
        if receipt.exists():
            meta["utc"] = json.loads(receipt.read_bytes())["utc"]
        else:
            meta["utc"] = datetime.now(UTC).isoformat()
        if meta["utc"] <= spec["locked_utc"]:
            raise ValueError("Unexpected receipt time")
        record(path, raw)
        record(receipt, json_bytes(meta))
        print(name, len(bars), "missing or empty", (end-start).days-len(bars), flush=True)
    # Confirm the first public archive before requesting other locked months.
    jobs = monthly_jobs()
    files = [acquire(directory, *jobs[0])]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for item in pool.map(lambda job:acquire(directory, *job), jobs[1:]):
            files.append(item)
    record(directory/"data-manifest.json", json_bytes(files))
    print("Verified monthly archives", len(files), flush=True)


def read():
    spec = locked()
    pages, holes = {}, []
    for name, start, end, url in bit_pages():
        path = DIR/name
        raw = path.read_bytes()
        m = json.loads(path.with_suffix(".receipt.json").read_bytes())
        if (m["url"] != url or m["digest"] != sha(raw) or m["protocol"] != LOCK
                or m["utc"] <= spec["locked_utc"]):
            raise ValueError("Archive changed")
        bars = parse_bitstamp(raw, start, end)
        if len(bars) != m["days"]:
            raise ValueError("Candle count changed")
        holes.extend(str(start+i*DAY) for i in range((end-start).days) if start+(i+1)*DAY not in bars)
        pages[name] = bars
    first = {d:bar for k, bars in pages.items() if k != "btc-2015.json" for d,bar in bars.items()}
    dest = DIR/"transfer"
    manifest = json.loads((dest/"data-manifest.json").read_bytes())
    if [(v["symbol"], v["month"]) for v in manifest] != [(s, str(m)[:7]) for s,m in monthly_jobs()]:
        raise ValueError("Unexpected transfer inputs")
    return {BTC:first}, {BTC:pages["btc-2015.json"]}, load_history(dest, {"assets":TRANSFER}), holes


if __name__ == "__main__":
    collect()
