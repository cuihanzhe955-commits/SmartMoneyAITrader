"""Fetch only the pre-registered Binance monthly spot archives; verify again offline."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path

from scripts.fetch_weekly_spot import acquire
from scripts.research_weekly_spot import Bar, DATA, DAY, read_rows, sha, verified_bars
from scripts.weekly_blind_archive import json_bytes, record

ROOT = Path("artifacts/dec12-weekly-risk-budget")
LOCK = "e5dce5c55ccc3ca0b383ef26f22a3185209f2229d641bbe781fad497856bb82e"


def plan():
    raw = (ROOT/"protocol.json").read_bytes()
    if sha(raw) != LOCK:
        raise ValueError("Protocol mismatch")
    spec = json.loads(raw)
    for name, digest in spec["pinned"].items():
        if sha(Path(name).read_bytes()) != digest:
            raise ValueError(f"Pinned input mismatch: {name}")
    return spec


def jobs(spec):
    for group in [*spec["groups"],spec["latest"]]:
        for s in group:
            for m in range(66 if s in spec["latest"] else 0,71):
                yield s,date(2021+m//12, m%12+1,1)


def collect():
    folder = ROOT/"market"
    folder.mkdir(exist_ok=True)
    tasks = list(jobs(plan()))
    def fetch(task):
        try:
            return acquire(folder,*task)
        except Exception as exc:
            return {"failed":str(exc),"symbol":task[0],"month":str(task[1])}
    with ThreadPoolExecutor(max_workers=5) as pool:
        archive = list(pool.map(fetch,tasks))
    missing = [m for m in archive if "failed" in m]
    if missing:
        record(ROOT/("missing-"+sha(json_bytes(missing))[:12]+".json"),json_bytes(missing))
        raise ValueError((len(missing),missing[:2]))
    record(ROOT/"manifest.json",json_bytes(archive))
    print(len(archive),sum(item["days"] for item in archive),sha(json_bytes(archive)))


@dataclass(frozen=True)
class Candle(Bar):
    opening: float


def read():
    spec = plan()
    meta = json.loads((ROOT/"manifest.json").read_bytes())
    tape = {}
    for (s,d),m in zip(jobs(spec),meta,strict=True):
        period = str(d)[:7]
        name = f"{s}-1d-{period}.zip"
        path = ROOT/"market"/name
        if (m["symbol"],m["month"],m["file"],m["url"]) != (s,period,name,
                f"{DATA}/monthly/klines/{s}/1d/{name}"):
            raise ValueError("Unexpected monthly identity")
        bars = verified_bars(path,s,period,m["sha256"])
        if len(bars) != m["days"]:
            raise ValueError("Day count mismatch")
        dest = tape.setdefault(s,{})
        for (end,b),row in zip(bars.items(),read_rows(path),strict=True):
            if end in dest or (dest and end != next(reversed(dest))+DAY):
                raise ValueError("Nonconsecutive day")
            dest[end] = Candle(b.high,b.low,b.close,b.quote,b.trades,float(row[1]))
    return tape


if __name__ == "__main__":
    collect()
