"""Offline common time grid. No forecast outcomes are fed to the feature builder."""

from __future__ import annotations

import calendar
import sys
import zipfile

import numpy as np

from scripts import spot_flow_archives as a
from scripts import spot_flow_features as ff
from scripts import spot_netprofit_data as d
from scripts import spot_regime_archives as ra
from scripts import spot_regime_context as ctx
from scripts import spot_regime_data as rd
from scripts import spot_regime_eval as re
from scripts import spot_regime_run as rr
from scripts import spot_regime_train as rt
from scripts import spot_shadow_data as ds
from scripts.spot_filter_run import offline

ROOT = a.ROOT
check = ds.check
HOUR = 3600000
MINUTE = 60000
FLOW_FIELDS = [*range(9), 12, 13, 14]
PRED_FIELDS = (
    "old_pred",
    "old_sd",
    "old_up",
    "old_loss",
    "regime_pred",
    "regime_sd",
    "regime_up",
    "regime_loss",
    "state_raw_second",
)
DIM = 120 + len(PRED_FIELDS) + len(ff.NAMES)


def frozen(p):
    return rt.load(ra.plan(), p["control"], rr.RECEIPT)


def payload(u, inventory, is_rate=False):
    f = a.local(u)
    a.verify(f, inventory[u])
    with zipfile.ZipFile(f) as zf:
        members = zf.infolist()
        check(
            len(members) == 1
            and members[0].filename == f.stem + ".csv"
            and members[0].file_size <= 18_000_000,
            "malformed ZIP",
        )
        with zf.open(members[0]) as src:
            if is_rate:
                check(
                    src.readline().strip() == b"calc_time,funding_interval_hours,last_funding_rate",
                    "funding columns",
                )
            return np.loadtxt(src, delimiter=",", comments=None)


def size(m):
    return calendar.monthrange(*map(int, m.split("-")))[1] * 1440


def rate(inventory, s, m):
    rows = payload(a.funding(s, m), inventory, True)
    expected = rd.start(m) + np.arange(0, size(m), 480) * MINUTE
    check(
        rows.shape == (len(expected), 3)
        and np.isfinite(rows).all()
        and np.all(rows[:, 1] == 8)
        and np.all(np.abs(rows[:, 0] - expected) < MINUTE)
        and np.all(np.diff(rows[:, 0]) > 0),
        "incomplete or off-grid funding",
    )
    return rows[:, [0, 2]]


def candle(inventory, s, m):
    rows = payload(d.archive.archive_url(s, m), inventory)
    n = size(m)
    start = rd.start(m)
    bars = rd.timeline(rows, n, start, MINUTE)
    ok = ((rows[:, 0] - start) % MINUTE == 0) & (rows[:, 6] == rows[:, 0] + MINUTE - 1)
    check(
        (rows[:, 10] <= rows[:, 7]).all() and (rows[:, 8] % 1 == 0).all(),
        "invalid taker notional or trade count",
    )
    tape = np.full((n, 3), np.nan)
    tape[((rows[ok, 0] - start) / MINUTE).astype(int)] = rows[ok][:, [7, 10, 8]]
    if m == "2024-08":
        bars[: 5 * 1440] = np.nan
        tape[: 5 * 1440] = np.nan
    return bars, tape


def context(inventory, bars, p, m):
    pair = bars[:, [p["assets"].index(s) for s in a.RATES]]
    h0 = rd.start(m)
    if m not in ("2022-01", "2024-08"):
        year, month = map(int, m.split("-"))
        prev = f"{year}-{month - 1:02d}" if month > 1 else f"{year - 1}-12"
        pre = np.column_stack([candle(inventory, s, prev)[0][-8 * 1440 :] for s in a.RATES])
        pair = np.vstack((pre, pair))
        h0 -= 192 * HOUR
    part = pair.reshape(-1, 60, 2)
    closes = part[:, -1].copy()
    closes[~np.isfinite(part).all(axis=(1, 2))] = np.nan
    x, state, valid = ctx.context(closes)
    return {"x": x, "state": state, "valid": valid, "price": closes}, h0


def grid(bars, m, hour0, hours, training):
    idx = np.arange(1440, len(bars) - 241, 5) if training else np.arange(1679, len(bars) - 241, 240)
    origin = rd.start(m)
    if m == "2024-08":
        idx = idx[idx + 1 >= 13 * 1440]
    stamps = origin + (idx + 1) * MINUTE
    slots = ctx.context_indices(stamps, hour0)
    check((slots >= 0).all() and (hour0 + (slots + 1) * HOUR <= stamps - 15 * MINUTE).all(), "future context")
    prefix = np.r_[0, np.cumsum(~np.isfinite(bars).all(1))]
    intact = prefix[idx - 1440] == prefix[idx + 242]
    valid = intact & hours["valid"][slots]
    check(len(idx) > 0 and valid.any(), "empty grid")
    stats = {
        "grid": len(idx),
        "available": int(valid.sum()),
        "coverage": float(valid.mean()),
        "minute_gap": int((~intact).sum()),
        "context_gap": int((intact & ~valid).sum()),
        "missing": np.isnan(bars[7200:] if m == "2024-08" else bars).sum(0).tolist(),
        "first": int(stamps[valid][0]),
        "last": int(stamps[valid][-1]),
    }
    return idx[valid], stamps[valid], slots[valid], stats


def pack(x, scale, macro, values, features):
    X = np.column_stack(
        [rt.pack(x, scale, macro), *(values[key] for key in PRED_FIELDS), features.reshape(len(x), -1)]
    ).astype(np.float32)
    check(X.shape == (len(scale), DIM) and np.isfinite(X).all(), "nonfinite model inputs")
    return X


def block(p, m, inventory, bundle, coeff, role):
    check(role in ("fit", "calibration", "secondary", "primary") and m in p[role], "date boundary")
    test = role in ("secondary", "primary")
    if test:
        check((ROOT / "sealed.json").is_file(), "holdout locked")
    d.yield_for_desk()
    raw = [candle(inventory, s, m) for s in p["assets"]]
    bars = np.column_stack([v[0] for v in raw])
    tape = np.stack([v[1] for v in raw], axis=1)
    rates = tuple(rate(inventory, s, m) for s in a.RATES)
    hours, h0 = context(inventory, bars, p, m)
    t, stamps, slots, stats = grid(bars, m, h0, hours, role == "fit")
    if test:
        re.causal_check(hours, slots, stamps, h0)
    x, scale = rd.past_features(bars, t)
    rd.verify_past(bars, t, x, scale, test)
    augmented = rt.augments(hours, bundle["macro"])[slots]
    states = hours["state"][slots].repeat(8)
    f = ff.features(bars, tape, t, stamps, rates)
    # Check the same computation on prefixes with future tape and rates physically absent.
    for j in np.unique([0, len(t) // 2, len(t) - 1]):
        end = t[j] + 1
        known = tuple(row[row[:, 0] <= stamps[j] - HOUR] for row in rates)
        past = ff.features(bars[:end], tape[:end], t[j : j + 1], stamps[j : j + 1], known)
        check(np.array_equal(past[0], f[j]), "look-ahead in flow features")
    v = re.predict(x, scale, states, augmented, bundle, coeff)
    X = pack(x, scale, augmented, v, f)
    entry = bars[t + 1]
    truth = ((bars[t + 241] / entry - 1) * 1e4).ravel()
    windows = np.lib.stride_tricks.sliding_window_view(bars, 240, axis=0)
    low = np.concatenate([windows[u + 2].min(-1) for u in np.array_split(t, max(1, len(t) // 400))])
    drop = (low <= entry * 0.995).ravel()
    stats.update(funding=[len(r) for r in rates], candidates=int(v["old_flag"].sum()), rows=len(X))
    if not test:
        return {
            "X": X,
            "scale": scale,
            "truth": truth,
            "drop": drop,
            "stamp": stamps.repeat(8),
            "old": v["old_flag"],
        }, stats
    paths = bars[t[:, None] + np.arange(1, 242)]
    check(
        np.array_equal(truth, ((paths[:, -1] / paths[:, 0] - 1) * 1e4).ravel())
        and np.array_equal(drop, (paths[:, 1:].min(1) <= paths[:, 0] * 0.995).ravel()),
        "outcome mismatch",
    )
    v.update(timestamp=stamps.repeat(8), truth=truth, drop=drop, market_state=states)
    return (stamps, paths, v, X, scale), stats


def prepare():
    sys.addaudithook(offline)
    p = a.plan()
    roster = a.inventory(p)
    bundle, coeff = frozen(p)
    stats = {}
    for role in ("fit", "calibration"):
        for m in p[role]:
            data, info = block(p, m, roster, bundle, coeff, role)
            info["sha256"] = rd.store(ROOT / "inputs" / (m + ".npz"), **data)
            stats[m] = info
            print(m, info["rows"], info["candidates"], info["funding"], flush=True)
    ds.save(
        ROOT / "inputs/receipt.json",
        {
            "months": stats,
            "protocol": a.LOCK,
            "source": ds.digest(__file__),
            "features": ds.digest(ff.__file__),
            "archive": ds.digest(a.__file__),
            "downloads": ds.digest(ROOT / "datasets/archives.json"),
        },
    )


def arrays(p, role, receipt):
    check(role in ("fit", "calibration"), "blocked split")
    path = ROOT / "inputs/receipt.json"
    check(ds.digest(path) == receipt, "matrix receipt")
    rec = a.read(path)
    check(
        rec["source"] == ds.digest(__file__)
        and rec["features"] == ds.digest(ff.__file__)
        and rec["archive"] == ds.digest(a.__file__)
        and rec["protocol"] == a.LOCK
        and rec["downloads"] == ds.digest(ROOT / "datasets/archives.json"),
        "provenance",
    )
    frames = []
    for m in p[role]:
        path = ROOT / "inputs" / (m + ".npz")
        check(ds.digest(path) == rec["months"][m]["sha256"], "matrix changed")
        with np.load(path, allow_pickle=False) as f:
            frames.append(dict(f))
    return {k: np.concatenate([r[k] for r in frames]) for k in frames[0]}


if __name__ == "__main__":
    prepare()
