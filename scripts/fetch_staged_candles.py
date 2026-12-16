"""Fixed public archive requests only. No key, market stream, trading or pilot code."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path("artifacts/dec12-weekly-scale")
LOCK = "dde770fad192cd12a209b8bb1b81ecc83406a40cb684851559e2ca4a85ffe5c4"
SYMBOLS = ("BTC-USD", "ETH-USD")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen():
    raw = (ROOT / "lock.json").read_bytes()
    if digest(raw) != LOCK:
        raise ValueError("Staged weekly specification changed")
    spec = json.loads(raw)
    for name, expected in spec["inputs"].items():
        if digest(Path(name).read_bytes()) != expected:
            raise ValueError(f"Baseline changed: {name}")
    return spec


def requests(spec):
    for symbol in SYMBOLS:
        start = date.fromisoformat(spec["new_data"]["open_from"])
        until = date.fromisoformat(spec["new_data"]["open_to_exclusive"])
        while start < until:
            end = min(until, start + timedelta(days=243))
            url = (f"https://api.exchange.coinbase.com/products/{symbol}/candles"
                   f"?start={start}T00:00:00Z&end={end}T00:00:00Z&granularity=86400")
            yield symbol, start, end, f"{symbol}-{start}.json", url
            start = end


def fetch():
    spec = frozen()
    folder = ROOT / "public"
    folder.mkdir(exist_ok=True)
    for _, _, _, name, url in requests(spec):
        dest = folder / name
        meta = dest.with_suffix(".receipt.json")
        if dest.exists() or meta.exists():
            receipt = json.loads(meta.read_bytes())
            if receipt["url"] != url or digest(dest.read_bytes()) != receipt["sha256"]:
                raise ValueError(f"Refusing to overwrite {name}")
            continue
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "SMAT/1.0 Historical Offline Research"})
                with urllib.request.urlopen(request, timeout=25) as response:
                    if response.status != 200 or response.url != url:
                        raise ValueError("Unexpected response origin")
                    raw = response.read(250_001)
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            except (TimeoutError, urllib.error.URLError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        rows = json.loads(raw)
        if len(raw) > 250_000 or not isinstance(rows, list) or not 1 <= len(rows) <= 300:
            raise ValueError(f"Invalid candle page {name}")
        receipt = {"url": url, "utc": datetime.now(timezone.utc).isoformat(),
                   "sha256": digest(raw), "rows": len(rows), "lock": LOCK}
        with dest.open("xb") as handle:
            handle.write(raw)
        with meta.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2)
        print(name, len(rows), receipt["sha256"][:12], flush=True)
        time.sleep(.5)


if __name__ == "__main__":
    fetch()
