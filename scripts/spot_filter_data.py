"""One frozen, offline conditional-screen experiment. Only fetch() needs public internet."""

from __future__ import annotations

import calendar
from pathlib import Path

import numpy as np

from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds
from scripts.spot_filter_diagnosis import PRIOR, ROOT

LOCK = "71174a2e342731d74e0c736a72b451898c65187a19f21e31fd24761a8698457a"
check = ds.check


def plan():
    path = ROOT / "protocol.json"
    check(ds.digest(path) == LOCK, "different filter protocol")
    p = d.d.load_json(path)
    parent = d.plan()
    check(
        p["reference"] == PRIOR == ds.digest(d.ROOT / "primary/result.json")
        and p["models"] == d.d.load_json(d.ROOT / "primary/result.json")["models"]
        and p["lineage"] == ds.digest(ROOT / "before.json")
        and p["diagnosis"] == ds.digest(ROOT / "replay125/result.json")
        and p["parent_protocol"] == d.LOCK
        and p["first_stage_fit"] == parent["fit"]
        and p["diagnostic_only"] == parent["primary"]
        and tuple(p["assets"]) == d.ASSETS,
        "wrong lineage",
    )
    check(
        max(p["first_stage_fit"] + p["diagnostic_only"]) < min(p["fit"])
        and max(p["fit"]) < min(p["primary"])
        and p["primary"] == sorted(set(p["primary"])),
        "dates",
    )
    cfg = p["costs"]
    check(
        (ev.books.CAPITAL, ev.books.TICKET, tr.FEE * 10000, tr.SLIP * 10000, tr.SLIP * 20000)
        == (
            cfg["capital"],
            cfg["ticket"],
            cfg["fee_bps_per_side"],
            cfg["slip_bps_per_side"],
            cfg["stress_bps_per_side"],
        ),
        "cash/cost model drift",
    )
    return p


def fetch():
    p = plan()
    reader = d.Public(p)
    try:
        rows = d.public_months(p, reader, ROOT / "public")
        d.archive.retain(ROOT / "inventory.json", ds.encode(rows))
        print("official monthly inventory", len(rows), ds.digest(ROOT / "inventory.json"), flush=True)
    finally:
        reader.close()


def prices(p, digest, month, role):
    check(role in ("fit", "primary") and month in p[role], "wrong role")
    path = ROOT / "inventory.json"
    check(ds.digest(path) == digest, "inventory changed")
    inventory = d.d.load_json(path)
    check([x["url"] for x in inventory] == d.source_urls(p), "archive roster")
    sources = {x["url"]: x for x in inventory}
    d.yield_for_desk()
    columns = []
    for asset in d.ASSETS:
        url = d.archive.archive_url(asset, month)
        key = url.rsplit("/", 1)[-1]
        file = ROOT / "public" / key
        seal = file.with_name(key + ".CHECKSUM")
        check(
            not file.is_symlink()
            and not seal.is_symlink()
            and d.archive.checksum(seal.read_bytes(), key) == sources[url]["sha256"]
            and file.stat().st_size == sources[url]["bytes"]
            and ds.digest(file) == sources[url]["sha256"],
            "archive seal",
        )
        columns.append(d.archive.series(file, sources[url], month))
    y, m = map(int, month.split("-"))
    table = np.column_stack(columns)
    check(table.shape == (calendar.monthrange(y, m)[1] * 1440, len(d.ASSETS)), "minute coverage")
    return table


def source_hashes():
    files = sorted(Path("scripts").glob("spot_filter*.py"))
    return {x.as_posix(): ds.digest(x) for x in files}


if __name__ == "__main__":
    fetch()
