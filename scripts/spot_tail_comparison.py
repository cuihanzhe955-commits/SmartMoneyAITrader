"""Independent price-path, turnover, veto and opportunity audit for the immutable tail experiment."""

import json
import zipfile
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_tail_data as d

check = store.require
ROOT = d.ROOT / "holdout"
OUT = d.ROOT / "audit"
DAY = 86400000
CAPITAL = 400.0
BUDGET = 25.0
LEVELS = {"base": 0.0015, "stress": 0.003}


def prices(files, sym, m):
    u = d.arch.ds.archive.archive_url(sym, m)
    f, info = files[u]
    check(store.digest(f) == info["sha256"], "price archive drift")
    with zipfile.ZipFile(f) as z:
        check(z.namelist() == [f.stem + ".csv"], "unexpected price archive")
        with z.open(z.namelist()[0]) as raw:
            a = np.loadtxt(
                raw, delimiter=",", usecols=[0, 4, 6], dtype=np.float64, comments=None
            )
    start = d.arch.rd.start(m)
    n = d.arch.flow.size(m)
    check(
        a.shape == (n, 3)
        and np.array_equal(a[:, 0], (start + 60_000 * np.arange(n)) * 1000)
        and np.all(a[:, 2] == a[:, 0] + 59_999_999)
        and np.isfinite(a).all()
        and (a[:, 1] > 0).all(),
        "broken minute ledger",
    )
    return a[:, 1]


def cashflows(path, slip):
    check(
        path.ndim == 2
        and len(path) == 241
        and 1 <= path.shape[1] <= 6
        and np.isfinite(path).all()
        and (path > 0).all()
        and slip in LEVELS.values(),
        "invalid independent mark",
    )
    quantity = BUDGET / 1.001 / 1.0015 / path[0]
    buy = quantity * path[0] * (1 + slip)
    sale = quantity * path * (1 - slip)
    marks = (sale * 0.999 - buy * 1.001).sum(axis=1)
    gross = (path[-1] - path[0]) * quantity
    fees = (buy + sale[-1]) * 0.001
    loss = (path[-1] + path[0]) * quantity * slip
    net = gross - fees - loss
    check(abs(marks[-1] - net.sum()) < 1e-8, "cash and ticket mismatch")
    return marks, {
        "gross": gross,
        "fee": fees,
        "slip": loss,
        "net": net,
        "spent": buy * 1.001,
    }


def week(t):
    stamp = datetime.fromtimestamp((int(t) + 60000) / 1000, UTC)
    return stamp.strftime("%G-W%V")


def ledger(stamps, paths, chosen, slip):
    check(
        chosen.shape == (len(stamps), 8)
        and chosen.dtype == bool
        and not chosen[:, [2, 4]].any()
        and (np.diff(stamps) >= 240 * 60000).all()
        and paths.shape == (len(stamps), 241, 8),
        "ledger chronology",
    )
    cash = high = CAPITAL
    trough = None
    peak_at = None
    max_dd = gross = fees = loss = 0.0
    by_week = defaultdict(float)
    pnl = np.zeros_like(chosen, dtype=np.float64)
    for j in np.flatnonzero(chosen.any(axis=1)):
        ix = chosen[j]
        marks, values = cashflows(paths[j][:, ix], slip)
        check(values["spent"].sum() <= cash + 1e-8, "insufficient simulated capital")
        start = int(stamps[j]) + 60_000
        for i, balance in enumerate(marks + cash):
            if balance > high:
                high = float(balance)
                peak_at = start + i * 60_000
            dd = (high - balance) / high
            if dd > max_dd:
                max_dd = float(dd)
                trough = {
                    "from_ms": peak_at,
                    "to_ms": start + i * 60_000,
                    "from": high,
                    "to": float(balance),
                }
        cash += float(marks[-1])
        gross += float(values["gross"].sum())
        fees += float(values["fee"].sum())
        loss += float(values["slip"].sum())
        by_week[week(stamps[j])] += float(marks[-1])
        pnl[j, ix] = values["net"]
    check(
        abs(pnl.sum() - (cash - CAPITAL)) < 1e-7
        and abs(gross - fees - loss - pnl.sum()) < 1e-7,
        "summed pnl drift",
    )
    n = int(chosen.sum())
    return {
        "cash": cash,
        "net": cash - CAPITAL,
        "return_pct": (cash / CAPITAL - 1) * 100,
        "gross": gross,
        "fee": fees,
        "slip": loss,
        "drawdown_pct": max_dd * 100,
        "trough": trough,
        "tickets": n,
        "mean": float(pnl[chosen].mean()) if n else None,
        "wins": int((pnl > 0).sum()),
        "held_ticket_hours": 4 * n,
        "active_weeks": len(by_week),
        "without_best_week": cash - CAPITAL - max(by_week.values())
        if len(by_week) > 1
        else None,
        "status": "traded" if n else "cash_only",
    }, pnl


def paired(left, right, old, new):
    check(
        left.shape == right.shape == old.shape == new.shape
        and left.dtype == right.dtype == bool
        and np.isfinite(old).all()
        and np.isfinite(new).all(),
        "bad paired evidence",
    )
    match = left & right
    check(
        np.allclose(old[match], new[match], rtol=0, atol=1e-9)
        and not old[~left].any()
        and not new[~right].any(),
        "shared trade value changed",
    )
    withheld = old[left & ~right]
    added = new[right & ~left]

    def totals(values):
        return {
            "n": len(values),
            "net": float(values.sum()),
            "wins": int((values > 0).sum()),
            "gains": float(values[values > 0].sum()),
            "losses": float(values[values < 0].sum()),
        }

    delta = float(new.sum() - old.sum())
    check(abs(delta - (added.sum() - withheld.sum())) < 1e-7, "switching impact drift")
    return {
        "common": totals(old[match]),
        "removed": totals(withheld),
        "added": totals(added),
        "delta": delta,
        "replacements": int(((left & ~right).any(1) & (right & ~left).any(1)).sum()),
    }


def cross_check(books, original):
    for name, levels in books.items():
        for level, b in levels.items():
            ref = original[name]["books"]["signal"][level]
            for k in (
                "cash",
                "tickets",
                "gross",
                "fee",
                "slip",
                "net",
                "return_pct",
                "drawdown_pct",
                "without_best_week",
            ):
                check(
                    abs((b[k] or 0) - (ref[k] or 0)) < 1e-7,
                    f"{name} {level} mismatch {k}",
                )
            check(
                (b["status"] == "cash_only") == (ref["tickets"] == 0),
                "wrong cash status",
            )


def load_result():
    p = d.plan()
    evidence = d.read(store.safe_path(d.ROOT / "verified.json"))
    check(
        evidence["reconciled"]
        and not evidence["promoted"]
        and evidence["model"] == d.model_id()
        and evidence["result"] == store.digest(ROOT / "result.json"),
        "missing settlement verification",
    )
    r = d.read(ROOT / "result.json")
    check(
        r["evidence"]["protocol"] == d.LOCK
        and r["evidence"]["model"] == evidence["model"]
        and r["forecasts"] == store.digest(ROOT / "forecasts.npz")
        and r["tickets"] == store.digest(ROOT / "tickets.jsonl")
        and r["execution"] == "none",
        "input drift",
    )
    with np.load(ROOT / "forecasts.npz", allow_pickle=False) as z:
        v = dict(z)
    return p, r, v, d.inventory(p)


def paths(p, v, files):
    panels, clock = [], []
    for m in p["holdout"]:
        bars = np.column_stack([prices(files, s, m) for s in p["assets"]])
        endpoints = np.arange(1680, len(bars) - 240, 240)
        prices0 = bars[endpoints[:, None] + np.arange(241)]
        clock.append(d.arch.rd.start(m) + endpoints * 60_000)
        panels.append(prices0)
    t = np.concatenate(clock)
    path = np.concatenate(panels)
    check(np.array_equal(t.repeat(8), v["timestamp"]), "time mismatch")
    check(
        np.allclose(
            (path[:, -1] / path[:, 0] - 1) * 10000,
            v["truth"].reshape(-1, 8),
            atol=1e-8,
            rtol=0,
        ),
        "gross marks mismatch",
    )
    check(
        np.allclose(
            (1 - path.min(1) / path[:, 0]) * 10000,
            v["observed_adverse"].reshape(-1, 8),
            atol=1e-8,
            rtol=0,
        ),
        "adverse curve mismatch",
    )
    return t, path


def compare(t, path, flags, original):
    books = {a: {} for a in flags}
    impact = {}
    for level, slip in LEVELS.items():
        realized = {}
        for arm, f in flags.items():
            books[arm][level], realized[arm] = ledger(t, path, f, slip)
        changes = {}
        for arm in (
            "old",
            "cal15",
            "raw15",
            "tail_affine",
            "tail_raw",
            "tail_scratch",
            "tail_no_guard",
        ):
            changes[arm + "_to_tail"] = paired(
                flags[arm], flags["tail"], realized[arm], realized["tail"]
            )
        impact[level] = changes
    cross_check(books, original)
    return {"books": books, "impact": impact, "timestamps": len(t)}


def run():
    p, r, v, files = load_result()
    t, x = paths(p, v, files)
    arms = {arm: v[arm + "_flag"].reshape(-1, 8) for arm in p["arms"]}
    q3 = t >= d.arch.rd.start("2026-07")
    result = {
        "evidence": store.digest(ROOT / "result.json"),
        "code": store.digest(__file__),
        "cash_only_not_a_win": True,
    }
    for name, ix in [("Q2", ~q3), ("Q3", q3), ("all", np.ones(len(t), dtype=bool))]:
        ref = r["combined"] if name == "all" else r["quarters"][name]
        result[name] = compare(
            t[ix], x[ix], {a: f[ix] for a, f in arms.items()}, ref["total"]
        )
    result.update({"reconciled": True, "promotion": False, "execution": "none"})
    store.publish_file(OUT / "independent.json", data=store.encode(result))
    print(
        json.dumps(
            {
                k: result["all"]["books"][k]["base"]
                for k in ("old", "raw15", "cal15", "tail")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    run()
