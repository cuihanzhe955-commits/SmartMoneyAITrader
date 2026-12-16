"""Choose the already registered roster solely by complete monthly checksums, before prices."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path

from scripts import spot_choice_archives as ar
from scripts import spot_model_store as store

ROOT = Path("artifacts/dec16-factor-v1")
POOLS = {
    "A": [
        "ANKR",
        "ARPA",
        "DEXE",
        "LQTY",
        "SUPER",
        "WOO",
        "ASTR",
        "SFP",
        "DUSK",
        "NEXO",
        "METIS",
    ],
    "B": ["AUDIO", "ETHFI", "PENGU", "SKL", "SSV", "ZEN", "TNSR", "ZETA", "YGG", "ILV"],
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


def run():
    policy = {
        "pools": POOLS,
        "months": list(ar.MONTHS),
        "filter": "First six per pool with all official checksums. Only confirmed 404 disqualifies.",
        "action": "checksum metadata only; no prices",
        "execution": "none",
        "promotion": False,
    }
    check(not (ROOT / "public").exists(), "already accessed test prices")
    store.publish_file(ROOT / "candidates.json", data=store.encode(policy))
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
