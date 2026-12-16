"""Independent re-pricing of the previous spot study incl. paired attribution and weekly concentration."""

from __future__ import annotations

import calendar
import json
from collections import defaultdict
from datetime import UTC, datetime
from math import fsum, isclose, isfinite
from pathlib import Path
from zipfile import ZipFile

from scripts import spot_model_store as store

check = store.require
ROOT = Path("artifacts/dec16-quality-v1")
PRIOR = Path("artifacts/dec16-relay-v1")
LEVELS = {"base": 0.0015, "stress": 0.003}
ARMS = ("peer", "rank_only", "relay")


def near(a, b):
    check(isclose(a, b, abs_tol=1e-8, rel_tol=1e-11), "price or ledger mismatch")


def history(root, rows, plan):
    pins = json.loads((root / "source-checksums.json").read_bytes())
    check(
        store.digest(root / "source-checksums.json") == plan["checksums"],
        "pin mismatch",
    )
    index = {u.rsplit("/", 1)[1]: sha for s in pins.values() for u, sha in s.items()}
    prices = {}
    for row in rows:
        a = row["asset"]
        t = row["time"]
        check(
            a in plan["targets"]
            and a == plan["assets"][row["index"]]
            and t % 14400000 == 0,
            "invalid trade identity",
        )
        d = datetime.fromtimestamp(t / 1000, UTC)
        key = (a, d.year, d.month)
        if key in prices:
            continue
        name = f"{a}-1m-{d:%Y-%m}.zip"
        f = store.safe_path(root / "public" / name)
        check(store.digest(f) == index[name], "archive checksum")
        left = int(datetime(d.year, d.month, 1, tzinfo=UTC).timestamp()) * 1000
        n = calendar.monthrange(d.year, d.month)[1] * 1440
        with ZipFile(f) as file:
            check(
                file.namelist() == [name[:-4] + ".csv"]
                and file.infolist()[0].file_size < 18_000_000,
                "unexpected archive",
            )
            buf = []
            with file.open(file.infolist()[0]) as raw:
                for j, line in enumerate(raw):
                    z = line.split(b",")
                    opened = (left + j * 60000) * 1000
                    check(
                        int(z[0]) == opened and int(z[6]) == opened + 59_999_999,
                        "unclosed or missing minute",
                    )
                    c = float(z[4])
                    check(isfinite(c) and c > 0, "invalid close")
                    buf.append(c)
            check(len(buf) == n, "month gap")
        prices[key] = (left, buf)
    return prices


def path(prices, z):
    d = datetime.fromtimestamp(z["time"] / 1000, UTC)
    left, month = prices[z["asset"], d.year, d.month]
    i = (z["time"] - left) // 60000
    p = month[i : i + 721]
    check(
        len(p) == 721
        and i >= 0
        and z["entry_ms"] == z["time"] + 60000
        and z["exit_ms"] == z["entry_ms"] + 43200000
        and z["week"] == f"{d.isocalendar().year:04d}-W{d.isocalendar().week:02d}",
        "holding clock",
    )
    near(z["entry"], p[0])
    near(z["exit"], p[-1])
    return p


def recompute(rows, prices, level):
    slip = LEVELS[level]
    cash = peak = 400.0
    dd = 0.0
    free = 0
    weekly = defaultdict(list)
    for z in rows:
        p = path(prices, z)
        check(
            z["entry_ms"] >= free and z["level"] == level, "overlap or wrong cost level"
        )
        free = z["exit_ms"]
        units = 25 / (1.001 * 1.0015 * p[0])
        buy = units * p[0] * (1 + slip)
        sell = units * p[-1] * (1 - slip)
        for name, v in {
            "units": units,
            "spent": buy * 1.001,
            "gross": units * (p[-1] - p[0]),
            "fee": (buy + sell) * 0.001,
            "slip": units * (p[-1] + p[0]) * slip,
            "net": sell * 0.999 - buy * 1.001,
        }.items():
            near(z[name], v)
        check(cash >= z["spent"], "overspend")
        cash -= buy * 1.001
        for close in p:
            nav = cash + units * close * (1 - slip) * 0.999
            peak = max(peak, nav)
            dd = max(dd, 100 * (peak - nav) / peak)
        cash += sell * 0.999
        weekly[z["week"]].append(z["net"])
    return cash - 400, dd, {k: fsum(v) for k, v in weekly.items()}


def certify(rows, prices, level, book):
    net, dd, weekly = recompute(rows, prices, level)
    check(
        len(rows) == book["tickets"] and weekly == book["weekly"],
        "tickets or weekly mismatch",
    )
    near(net, book["net"])
    near(dd, book["drawdown_pct"])
    best = max(sorted(weekly), key=weekly.get, default=None)
    check(best == book["best_week"], "best week mismatch")
    other = [z for z in rows if z["week"] != best]
    if other:
        net2, dd2, _ = recompute(other, prices, level)
        near(net2, book["without_best_week"])
        near(dd2, book["excluded_best_week"]["drawdown_pct"])
        check(len(other) == book["excluded_best_week"]["tickets"], "filtered count")
    else:
        check(book["without_best_week"] is None, "no score without independent weeks")
    return {
        "tickets": len(rows),
        "net": net,
        "drawdown_pct": dd,
        "active_weeks": len(weekly),
        "best": best,
        "without_best": book["without_best_week"],
        "remaining": len(other),
        "single_net": fsum(z["net"] for z in rows if z["options"] == 1),
        "multi_net": fsum(z["net"] for z in rows if z["options"] > 1),
    }


def attribution(entries, forecasts, dates):
    """Decompose actual P/L relative to equal-notional six-coin moves at matched times."""
    import numpy as np

    from scripts.spot_swing_ledger import TARGETS

    dates = dates.reshape(-1, 8)
    check(
        (dates == dates[:, :1]).all() and (np.diff(dates[:, 0]) > 0).all(),
        "wrong forecast calendar",
    )
    idx = {int(t): i for i, t in enumerate(dates[:, 0])}
    y = forecasts.reshape(-1, 8)
    check(y.shape == dates.shape and np.isfinite(y).all(), "incomplete return panel")
    money = 25 / (1.001 * 1.0015)
    out = {}
    for arm in ARMS:
        group = [z for z in entries if z["arm"] == arm and z["level"] == "base"]
        beta = []
        alpha = []
        for z in group:
            realised = y[idx[z["time"]]]
            near(money * realised[z["index"]] / 10000, z["gross"])
            basket = money * float(np.mean(realised[list(TARGETS)])) / 10000
            beta.append(basket)
            alpha.append(z["gross"] - basket)
        out[arm] = {
            "basket_gross": fsum(beta),
            "excess_gross": fsum(alpha),
            "gross": fsum(z["gross"] for z in group),
            "cost": fsum(z["fee"] + z["slip"] for z in group),
            "basket_negative": sum(z < 0 for z in beta),
            "losses_on_negative_basket": sum(
                z["net"] < 0 and bench < 0 for z, bench in zip(group, beta, strict=True)
            ),
        }
        near(
            out[arm]["basket_gross"] + out[arm]["excess_gross"] - out[arm]["cost"],
            fsum(z["net"] for z in group),
        )
    return out


def audit(root=PRIOR):
    def read(name):
        return json.loads((root / name).read_bytes())

    r = read("result.json")
    verified = read("verified.json")
    check(
        verified["verified"]
        and r["reconciled"]
        and not r["promotion"]
        and r["execution"] == "none",
        "not verified",
    )
    for file, h in {
        "result.json": verified["result"],
        "REPORT.md": verified["report"],
        "protocol.json": r["plan"],
        "models/model.json": r["model"],
        "tickets.jsonl": r["tickets_sha"],
        "choices.jsonl": r["choices_sha"],
        "forecasts.npz": r["forecast_sha"],
        "archives.json": r["archive"],
    }.items():
        check(store.digest(root / file) == h, "receipt changed")
    plan = read("protocol.json")
    entries = [
        json.loads(line) for line in (root / "tickets.jsonl").read_bytes().splitlines()
    ]
    rows = [z for z in entries if z["arm"] in ARMS]
    prices = history(root, rows, plan)
    result = {
        "source": verified["result"],
        "forecast_hash": r["forecast_sha"],
        "exploratory": True,
        "execution": "none",
        "months_repriced": len(prices),
    }
    for level in LEVELS:
        groups = {
            k: [z for z in rows if z["arm"] == k and z["level"] == level] for k in ARMS
        }
        result[level] = {
            k: certify(group, prices, level, r["books"][k]["books"][level])
            for k, group in groups.items()
        }
        for k in ARMS[1:]:
            a = groups["peer"]
            b = groups[k]
            changes = []
            for old, new in zip(a, b, strict=True):
                check(
                    old["time"] == new["time"] and old["options"] == new["options"],
                    "unpaired entry",
                )
                near(old["spent"], new["spent"])
                if old["asset"] != new["asset"]:
                    check(old["options"] >= 2, "replaced a singleton")
                    changes.append(
                        {
                            "week": old["week"],
                            "time": old["time"],
                            "from": old["asset"],
                            "to": new["asset"],
                            "gain": new["net"] - old["net"],
                        }
                    )
            delta = fsum(z["gain"] for z in changes)
            near(delta, result[level][k]["net"] - result[level]["peer"]["net"])
            result[level][k].update(
                changes=changes, better=sum(z["gain"] > 0 for z in changes), delta=delta
            )
    import numpy as np

    with np.load(root / "forecasts.npz", allow_pickle=False) as source:
        result["attribution"] = attribution(
            rows, source["swing_truth"], source["timestamp"]
        )
    return result
