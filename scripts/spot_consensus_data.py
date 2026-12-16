"""Pinned eight-symbol spot months. Fetch is the only phase that opens public HTTPS."""

from __future__ import annotations

import calendar
import sys
from pathlib import Path

import numpy as np

from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds

ROOT = Path("artifacts/dec14-consensus-v1")
PREVIOUS = Path("artifacts/dec14-filter-v1")
LOCK = "b40387ee6d9af114c0e57164ccb85b7f24c90664960bada6f28592da53ee9628"
check = ds.check


def plan():
    path = ROOT / "protocol.json"
    check(ds.digest(path) == LOCK, "unrecognized protocol")
    p = d.d.load_json(path)
    parent = d.plan()
    check(
        p["lineage"] == ds.digest(ROOT / "before.json")
        and p["reference"] == ds.digest(PREVIOUS / "holdout/result.json")
        and p["parent"] == d.LOCK
        and p["legacy"] == d.hd.plan()["seeds"] == parent["old_seeds"]
        and p["previous"] == parent["seeds"]
        and len(set(p["enhanced"])) == 12,
        "lineage",
    )
    months = p["fit"] + p["primary"]
    check(
        months == sorted(set(months))
        and max(p["fit"]) < min(p["primary"])
        and max(months) < min(parent["fit"])
        and len(months) == 15
        and tuple(p["assets"]) == d.ASSETS,
        "chronology or basket changed",
    )
    c = p["costs"]
    check(
        (ev.books.CAPITAL, ev.books.TICKET, tr.FEE * 1e4, tr.SLIP * 1e4, tr.SLIP * 2e4)
        == (c["capital"], c["ticket"], c["fee_bps_each"], c["slip_bps_each"], c["stress_slip_bps_each"]),
        "costs",
    )
    return p


def fetch():
    p = plan()
    reader = d.Public(p)
    try:
        rows = d.public_months(p, reader, ROOT / "public")
        d.archive.retain(ROOT / "inventory.json", ds.encode(rows))
        print("sealed", len(rows), ds.digest(ROOT / "inventory.json"), flush=True)
    finally:
        reader.close()


def roster(p, digest):
    f = ROOT / "inventory.json"
    check(ds.digest(f) == digest, "price manifest changed")
    items = d.d.load_json(f)
    check(
        [r["url"] for r in items] == d.source_urls(p)
        and len(items) == len(d.ASSETS) * len(p["fit"] + p["primary"]),
        "archive list changed",
    )
    return {r["url"]: r for r in items}


def month_prices(p, inventory, month, role):
    check(role in ("fit", "primary") and month in p[role], "unexpected cohort")
    d.yield_for_desk()
    columns = []
    gaps = []
    for symbol in p["assets"]:
        url = d.archive.archive_url(symbol, month)
        filename = url.rsplit("/", 1)[-1]
        source = ROOT / "public" / filename
        seal = source.with_name(filename + ".CHECKSUM")
        check(
            not seal.is_symlink()
            and d.archive.checksum(seal.read_bytes(), filename) == inventory[url]["sha256"],
            "official seal changed",
        )
        try:
            columns.append(d.archive.series(source, inventory[url], month))
        except ValueError as exc:
            if str(exc) not in ("missing minute or non-finite value", "open/close clock or duplicate"):
                raise
            # A corrupt, malformed or non-finite panel is fatal. Only an actual grid defect can
            # disqualify a whole month. Never use a selected subset of its timestamps or assets.
            gaps.append(grid_defect(source, symbol, month))
    if gaps:
        return None, gaps
    table = np.column_stack(columns)
    check(table.shape == (minute_count(month), len(p["assets"])), "minute count")
    return table, []


def minute_count(month):
    return calendar.monthrange(*map(int, month.split("-")))[1] * 1440


def grid_defect(source, symbol, month):
    import zipfile
    from datetime import UTC, datetime

    with zipfile.ZipFile(source) as file, file.open(source.stem + ".csv") as fd:
        rows = np.loadtxt(fd, delimiter=",", comments=None)
    check(rows.ndim == 2 and rows.shape[1] == 12 and np.isfinite(rows).all(), "invalid rows")
    first = int(datetime.fromisoformat(month + "-01").replace(tzinfo=UTC).timestamp() * 1e3)
    expected = first + np.arange(minute_count(month), dtype=np.int64) * 60000
    missing = np.setdiff1d(expected, rows[:, 0])
    duplicates = len(rows) - len(np.unique(rows[:, 0]))
    check(len(missing) or duplicates, "not an eligible time gap")
    return {
        "asset": symbol,
        "actual": len(rows),
        "missing": len(missing),
        "duplicate": duplicates,
        "first_missing_ms": int(missing[0]) if len(missing) else None,
    }


def coverage(p, months):
    dates = [m for m in p["fit"] if m in months]
    held = [m for m in p["primary"] if m in months]
    check(len(dates) >= 6 and len(held) >= 3 and max(dates) < min(held), "too few complete months")
    return dates, held


def prepare():
    p = plan()
    manifest = ds.digest(ROOT / "inventory.json")
    inventory = roster(p, manifest)
    dst = ROOT / "inputs"
    check(not dst.is_symlink() and not (dst / "receipt.json").exists(), "inputs already sealed")
    rows = {}
    quality = {}
    missing = {}
    for role in ("fit", "primary"):
        for month in p[role]:
            table, gaps = month_prices(p, inventory, month, role)
            if gaps:
                missing[month] = gaps
                print("excluded entire month", month, gaps, flush=True)
                continue
            quality[month] = len(table)
            if role == "fit":
                panel = d.hd.panel(table, p["assets"], True)
                matrix = np.column_stack([panel["x"], panel["scale"], panel["target"], panel["drop"]]).astype(
                    np.float32
                )
                check(
                    np.array_equal(
                        panel["minute"], np.repeat(np.arange(915, len(table) - 241, 5), len(d.ASSETS))
                    ),
                    "broken peer alignment",
                )
                target = dst / (month + ".npy")
                check(not target.is_symlink(), "matrix link")
                if target.exists():
                    check(
                        np.array_equal(np.load(target, allow_pickle=False), matrix),
                        "existing fit artifact differs",
                    )
                else:
                    with target.open("xb") as out:
                        np.save(out, matrix, allow_pickle=False)
                rows[month] = {"n": len(matrix), "sha256": ds.digest(target)}
            print("checked", role, month, len(table), flush=True)
    fit, hold = coverage(p, quality)
    check(sorted(rows) == fit, "incorrect feature dates")
    record = {
        "protocol": LOCK,
        "builder": ds.digest(__file__),
        "inventory": manifest,
        "months": rows,
        "minutes": quality,
        "gaps": missing,
        "holdout": hold,
        "complete": not bool(missing),
    }
    print(
        "receipt",
        ds.save(dst / "receipt.json", record),
        "train",
        sum(r["n"] for r in rows.values()),
        "test",
        hold,
        flush=True,
    )


def receipt(p, digest):
    src = ROOT / "inputs"
    f = src / "receipt.json"
    check(ds.digest(f) == digest, "feature receipt mismatch")
    q = d.d.load_json(f)
    check(
        q["protocol"] == LOCK
        and q["builder"] == ds.digest(__file__)
        and q["inventory"] == ds.digest(ROOT / "inventory.json"),
        "input lineage",
    )
    a, b = coverage(p, q["minutes"])
    check(
        sorted(q["months"]) == a
        and q["holdout"] == b
        and q["complete"] == (not q["gaps"])
        and set(q["minutes"]).isdisjoint(q["gaps"])
        and set(q["minutes"]) | set(q["gaps"]) == set(p["fit"] + p["primary"]),
        "training/test overlap or omission",
    )
    for month, info in q["months"].items():
        check(
            info["n"] % len(d.ASSETS) == 0 and ds.digest(src / (month + ".npy")) == info["sha256"],
            "fit checksum",
        )
    return q


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in ("fetch", "prepare"), "use fetch or prepare")
    (fetch if sys.argv[1] == "fetch" else prepare)()
