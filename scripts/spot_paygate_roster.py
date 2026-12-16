"""Choose the already registered roster solely by complete monthly checksums, before prices."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path

from scripts import spot_choice_archives as ar
from scripts import spot_model_store as store

ROOT = Path("artifacts/dec17-paygate-v1")
POOLS = {
    "A": [
        "RIF",
        "POWR",
        "UMA",
        "WAXP",
        "REQ",
        "GAS",
        "LRC",
        "LSK",
        "RARE",
        "DENT",
        "TFUEL",
        "ALICE"
    ],
    "B": [
        "EDU",
        "KNC",
        "ARDR",
        "AGLD",
        "CHR",
        "MAV",
        "BNT",
        "IOST",
        "FIDA",
        "HFT",
        "VANRY",
        "CGPT",
        "COS",
        "CYBER",
        "VTHO",
        "ENA"
    ]
}
check = store.require


def roster(selected):
    check(set(selected) == set(POOLS), "wrong groups")
    groups = {}
    for name, pool in POOLS.items():
        chosen = selected[name]
        check(
            len(chosen) == 6
            and len(set(chosen)) == 6
            and [s for s in pool if s in chosen] == chosen,
            "unknown or unordered target",
        )
        targets = [s + "USDT" for s in chosen]
        groups[name] = [*targets[:2], "BTCUSDT", targets[2], "ETHUSDT", *targets[3:]]
    return groups


def select(name):
    selected = []
    for coin in POOLS[name]:
        if not re.fullmatch(r"[A-Z]{2,10}", coin):
            print("incompatible with frozen archive reader", coin, flush=True)
            continue
        path = store.safe_path(ROOT / "pins" / (coin + ".json"))
        symbol = coin + "USDT"
        urls = [ar._url(symbol, m) for m in ar.MONTHS]
        if not path.exists():
            api = ar.arch.ds.Public({"fit": [], "primary": [], "recent_days": []})
            api.allow = {u + ".CHECKSUM" for u in urls}
            rows = {}
            try:
                for url in urls:
                    for attempt in range(3):
                        try:
                            raw = api.read(url + ".CHECKSUM", 512)
                            break
                        except (OSError, IncompleteRead):
                            if attempt == 2:
                                raise
                            time.sleep(3 * (1 + attempt))
                    rows[url] = ar.arch.ds.archive.checksum(raw, url.split("/")[-1])
            except ar.arch.ds.Refusal as error:
                if str(error) != "public archive HTTP 404":
                    raise
                rows = {"missing": url}
            finally:
                api.close()
            store.publish_file(path, data=store.encode(rows))
        rows = json.loads(path.read_bytes())
        if set(rows) == {"missing"}:
            check(rows["missing"] in urls, "unexpected missing month")
            print("404", rows["missing"], flush=True)
            continue
        check(set(rows) == set(urls), "incomplete pins")
        for pin in rows.values():
            store.checked_id(pin)
        selected.append(coin)
        print("pinned", name, symbol, len(rows), flush=True)
        if len(selected) == 6:
            return selected
    raise ValueError("insufficient published history")


def exclusions():
    # Previous asset and protocol inventories only. No trade or return data.
    coins = {coin for group in POOLS.values() for coin in group}
    check(len(coins) == sum(map(len, POOLS.values())), "reused candidate")
    used = {}
    for path in sorted(Path("artifacts").glob("*/protocol.json")):
        if path.parent == ROOT:
            continue
        text = store.safe_path(path).read_text("utf8")
        for c in coins:
            if f'"{c}USDT"' in text or f'"{c}"' in text:
                used[c] = path.parent.name
    check(not used, f"reused protocol symbols: {used}")


def run():
    exclusions()
    policy = {
        "pools": POOLS,
        "coverage": "Unused FocusNet reserves first, then fixed additions. No target in local artifacts/*/protocol.json. Calendar reused; coverage selection bias.",
        "trial": "Add one magnitude-weighted cost-coverage loss to FocusNet. Same decoder, policy, costs and safety gates. Blind cross-asset test vs six controls, shared dates.",
        "months": list(ar.MONTHS),
        "filter": "First six per pool with all official checksums. Only confirmed 404 disqualifies.",
        "action": "checksum metadata only; no prices",
        "execution": "none",
        "promotion": False,
    }
    check(not (ROOT / "public").exists(), "already accessed test prices")
    store.publish_file(ROOT / "candidates.json", data=store.encode(policy))
    store.publish_file(
        ROOT / "eligible.json",
        data=store.encode(
            {
                "manifest": store.digest(ROOT / "candidates.json"),
                "adapter": "Before checksum lookups require [A-Z]{2,10} per spot_shadow_tail_data.archive_url. Preserve prior list and order. 404 is the only exclusion after admission.",
                "unsupported": [
                    c
                    for pool in POOLS.values()
                    for c in pool
                    if not re.fullmatch(r"[A-Z]{2,10}", c)
                ],
            }
        ),
    )
    with store.exclusive(ROOT / "pins.lock"), ThreadPoolExecutor(max_workers=2) as pool:
        selected = dict(zip(POOLS, pool.map(select, POOLS), strict=True))
        groups = roster(selected)
        pins = {
            s + "USDT": json.loads((ROOT / "pins" / (s + ".json")).read_bytes())
            for x in selected.values()
            for s in x
        }
        check(len(pins) == 12, "duplicate asset")
        store.publish_file(ROOT / "groups.json", data=store.encode(groups))
        store.publish_file(ROOT / "source-checksums.json", data=store.encode(pins))
        print(groups, flush=True)
