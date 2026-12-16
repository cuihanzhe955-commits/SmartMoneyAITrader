"""One fixed four-hour price sensitivity. Reports are hypothetical and cannot be exchange fills."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_horizon_data as data, spot_shadow_horizon as model
from scripts.spot_demo_feedback import cost_factor
from scripts.spot_shadow_gpu_score import quality

FEE = 0.001
SLIP = 0.0015
CAPITAL = 400.0
TICKET = 25.0
MODES = ("signal", "basket", "shuffle")


def choose(mu, sd, up):
    ds.check(
        mu.shape == sd.shape == up.shape
        and np.isfinite(mu).all()
        and np.isfinite(sd).all()
        and (sd >= 0).all()
        and ((up >= 0) & (up <= 1)).all(),
        "invalid estimate",
    )
    return (mu - sd > (1 / cost_factor(FEE, SLIP) - 1) * 1e4) & (up > 0.5)


def exposure(mask, mode, rng):
    k = int(mask.sum())
    ds.check(mask.ndim == 1 and len(mask) == 8 and mask.dtype == np.bool_, "incorrect basket")
    if mode == "signal":
        weights = mask.astype(np.float64)
    elif mode == "basket":
        weights = np.full(len(mask), k / len(mask))
    elif mode == "shuffle":
        weights = rng.permutation(mask).astype(np.float64)
    else:
        raise ValueError("unknown comparison")
    ds.check(weights.sum() == k and (weights <= 1).all(), "unmatched tickets")
    return TICKET * weights


def reprice(path, allocation, slip):
    """Same quantities under both stress levels. Mark each minute by immediate liquidation value."""
    ds.check(
        path.shape == (241, len(allocation))
        and np.isfinite(path).all()
        and (path > 0).all()
        and np.isfinite(allocation).all()
        and (allocation >= 0).all(),
        "four-hour price gap",
    )
    qty = allocation / (path[0] * (1 + SLIP) * (1 + FEE))
    buy = qty * path[0] * (1 + slip)
    paid = buy * (1 + FEE)
    bids = qty[None, :] * path * (1 - slip)
    marks = (bids * (1 - FEE) - paid[None, :]).sum(axis=1)
    raw = float(((path[-1] - path[0]) * qty).sum())
    adjustment = float(((path[-1] + path[0]) * qty).sum() * slip)
    fees = float((bids[-1] + buy).sum() * FEE)
    result = float(marks[-1])
    ds.check(abs(raw - adjustment - fees - result) < 1e-8, "gross/fees mismatch")
    return marks, dict(spent=float(paid.sum()), gross=raw, slippage=adjustment, fees=fees, net=result)


def evaluate_market(month, p, nets):
    bars = data.prices(month, p)
    r = data.panel(bars, p["assets"], False)
    mu, sd, up, loss = model.predict(nets, r["x"], r["scale"])
    mask = choose(mu, sd, up)
    records = []
    width = len(p["assets"])
    previous = -1
    start = datetime.fromisoformat(month + "-01T00:00:00+00:00")
    rng = np.random.default_rng(int(month.replace("-", "")))
    for i, t in enumerate(r["minute"][::width]):
        t = int(t)
        ds.check(t + 1 >= previous and np.all(r["minute"][i * width : (i + 1) * width] == t), "overlap")
        previous = t + 241
        selected = mask[i * width : (i + 1) * width]
        if not selected.any():
            continue
        period = bars[t + 1 : t + 242]
        entry = start + timedelta(minutes=t + 2)
        year, week, _ = entry.isocalendar()
        row = dict(
            month=month,
            when=entry.isoformat(),
            end=(entry + timedelta(minutes=240)).isoformat(),
            week=f"{year}-W{week:02d}",
            k=int(selected.sum()),
            tick=t,
            symbols=[asset for asset, flag in zip(p["assets"], selected, strict=True) if flag],
            ledgers={},
        )
        for mode in MODES:
            allocation = exposure(selected, mode, rng)
            row["ledgers"][mode] = {}
            for level, slip in (("base", SLIP), ("stress", 2 * SLIP)):
                equity, parts = reprice(period, allocation, slip)
                row["ledgers"][mode][level] = (equity, parts)
        records.append(row)
    return dict(
        target=r["target"],
        pred=mu,
        sd=sd,
        up=up,
        loss=loss,
        actual_drop=r["drop"],
        flag=mask,
        minute=r["minute"],
    ), records


def ledger(records, mode, level):
    cash = peak = CAPITAL
    fees = slip = gross = worst = 0.0
    weeks = defaultdict(float)
    count = 0
    last = ""
    for entry in records:
        ds.check(last <= entry["when"] and entry["when"] < entry["end"], "noncausal allocation")
        last = entry["end"]
        path, parts = entry["ledgers"][mode][level]
        ds.check(
            cash >= parts["spent"] and len(path) == 241 and np.isfinite(path).all(), "cash or path missing"
        )
        curve = cash + path
        peak_path = np.maximum.accumulate(np.r_[peak, curve])[1:]
        worst = max(worst, float(np.max(1 - curve / peak_path)))
        peak = float(peak_path[-1])
        cash += parts["net"]
        gross += parts["gross"]
        fees += parts["fees"]
        slip += parts["slippage"]
        weeks[entry["week"]] += parts["net"]
        count += entry["k"]
    net = cash - CAPITAL
    ds.check(
        abs(net + fees + slip - gross) < 1e-7 and abs(sum(weeks.values()) - net) < 1e-7, "account mismatch"
    )
    best = max(weeks, key=weeks.get) if weeks else None
    return dict(
        tickets=count,
        groups=len(records),
        gross=gross,
        fee=fees,
        slip=slip,
        net=net if count else None,
        cash=cash,
        return_pct=net * 100 / CAPITAL if count else None,
        drawdown_pct=worst * 100 if count else None,
        best_week=best,
        without_best_week=net - weeks[best] if len(weeks) > 1 else None,
        weekly=dict(weeks),
    )


def report(data, records):
    y = data["target"]
    stats = quality(y, data["pred"])
    stats.update(
        flat_mae=float(np.abs(y).mean()),
        maximum=float(data["pred"].max()),
        max_net_edge=float((data["pred"] - data["sd"]).max()),
        constant=max(int((y > 0).sum()), int((y < 0).sum())) / max(stats["moving"], 1),
        risk_brier=float(np.mean((data["loss"] - data["actual_drop"]) ** 2)),
    )
    ds.check(int(data["flag"].sum()) == sum(v["k"] for v in records), "lost tickets")
    return dict(
        quality=stats,
        books={mode: {s: ledger(records, mode, s) for s in ("base", "stress")} for mode in MODES},
    )


def gate(months, total):
    fails = []
    for m, r in months.items():
        if r["quality"]["mae"] >= r["quality"]["flat_mae"]:
            fails.append(m + ":mae")
        for level in ("base", "stress"):
            book = r["books"]["signal"][level]
            basket = r["books"]["basket"][level]
            if book["tickets"] < 30 or book["net"] <= max(0, basket["net"]):
                fails.append(m + ":" + level)
    if total["quality"]["accuracy"] is None or total["quality"]["accuracy"] <= total["quality"]["constant"]:
        fails.append("direction")
    for level in ("base", "stress"):
        book = total["books"]["signal"][level]
        if (
            book["drawdown_pct"] is None
            or book["drawdown_pct"] > 2.0
            or (book["without_best_week"] or 0) <= 0
        ):
            fails.append(level + ":robustness")
    return dict(academic_only=not fails, failures=fails, execution="none", profit_verified=False)


def evaluate(folder):
    p = data.plan()
    nets = model.load(folder)
    monthly = {}
    store = {}
    receipts = []
    dev = {}
    for m in p["development"] + p["holdout"]:
        rows, events = evaluate_market(m, p, nets)
        if m in p["development"]:
            dev[m] = report(rows, events)
            continue
        monthly[m] = report(rows, events)
        store[m] = rows
        receipts.extend(events)
    total = report(
        {k: np.concatenate([v[k] for v in store.values()]) for k in next(iter(store.values()))}, receipts
    )
    transactions = []
    for e in receipts:
        rec = {k: v for k, v in e.items() if k != "ledgers"}
        rec["books"] = {
            mode: {level: pair[1] for level, pair in vals.items()} for mode, vals in e["ledgers"].items()
        }
        transactions.append(rec)
    vectors = {k + "_" + name: series for k, values in store.items() for name, series in values.items()}
    digest = hashlib.sha256()
    for key, series in sorted(vectors.items()):
        digest.update(key.encode() + np.ascontiguousarray(series).tobytes())
    result = dict(
        frozen=data.LOCK,
        archive=data.TEST,
        model=ds.digest(folder / "model.json"),
        scorer=ds.digest(__file__),
        trial_inputs="closed minute prices only, no spread or execution data",
        gate=gate(monthly, total),
        development=dev,
        monthly=monthly,
        pooled=total,
        forecast_sha256=digest.hexdigest(),
        ledger_sha256=hashlib.sha256(ds.encode(transactions)).hexdigest(),
    )
    return result, transactions, vectors


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["score", "recheck"])
    args = cli.parse_args()
    folder = data.ROOT / "six"
    out, trades, values = evaluate(folder)
    if args.action == "score":
        with (folder / "price_vectors.npz").open("xb") as f:
            np.savez_compressed(f, **values)
        ds.save(folder / "hypothetical.json", trades)
        ds.save(folder / "report.json", out)
    else:
        ds.check(
            ds.encode(trades) == (folder / "hypothetical.json").read_bytes()
            and ds.encode(out) == (folder / "report.json").read_bytes(),
            "changed result",
        )
        with np.load(folder / "price_vectors.npz", allow_pickle=False) as z:
            ds.check(
                set(z.files) == set(values) and all(np.array_equal(z[key], v) for key, v in values.items()),
                "historical estimate changed",
            )
    print(args.action, out["gate"], out["forecast_sha256"], flush=True)
