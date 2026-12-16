"""Offline analysis inputs. Collect only fixed Binance public historical archives."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from scripts.fetch_weekly_spot import acquire
from scripts.research_weekly_spot import DATA, Bar, read_rows, sha, verified_bars
from scripts.weekly_blind_archive import json_bytes, record

ROOT = Path("artifacts/dec12-weekly-payoff")
LOCK = "3a517f9d45f9834d753ccffe3f60f4a8d7a3a0e9690103dd4e195578329f7a09"


def protocol():
    raw = (ROOT/"protocol.json").read_bytes()
    if sha(raw) != LOCK:
        raise ValueError("Payoff plan changed")
    spec = json.loads(raw)
    for name,h in spec["pinned"].items():
        if sha(Path(name).read_bytes()) != h:
            raise ValueError(f"Changed dependency {name}")
    return spec


def jobs(spec):
    return [(s, date(2021+i//12, 1+i%12, 1))
            for group in spec["groups"] for s in group for i in range(69)]


def collect():
    requests = jobs(protocol())
    folder = ROOT/"market"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(lambda task:acquire(folder,*task), requests))
    record(ROOT/"manifest.json", json_bytes(manifest))
    print(len(manifest), "monthly archives", sum(m["days"] for m in manifest), "days")


@dataclass(frozen=True)
class FlowBar(Bar):
    buyer_quote: float


def read_flow():
    spec = protocol()
    manifest = json.loads((ROOT/"manifest.json").read_bytes())
    tape = {s:{} for group in spec["groups"] for s in group}
    for (s,d),item in zip(jobs(spec),manifest,strict=True):
        month = str(d)[:7]
        name = f"{s}-1d-{month}.zip"
        path = ROOT/"market"/name
        if (item["file"]!=name or item["symbol"]!=s or item["month"]!=month
                or item["url"]!=f"{DATA}/monthly/klines/{s}/1d/{name}"):
            raise ValueError("Input identity changed")
        bars = verified_bars(path,s,month,item["sha256"])
        for (key,bar),row in zip(bars.items(),read_rows(path),strict=True):
            buy, base_buy = float(row[10]), float(row[9])
            if (key in tape[s] or not 0 <= buy <= bar.quote or not 0 <= base_buy <= float(row[5])
                    or (buy>0 and not (base_buy>0 and bar.low-1e-5 <= buy/base_buy <= bar.high+1e-5))):
                raise ValueError(f"Bad taker volume: {s} {key}")
            tape[s][key] = FlowBar(bar.high,bar.low,bar.close,bar.quote,bar.trades,buy)
    return tape


if __name__ == "__main__":
    collect()
