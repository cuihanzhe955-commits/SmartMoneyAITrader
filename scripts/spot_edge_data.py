"""Read the locked six-asset test universe and two context assets in the original slots."""

from __future__ import annotations

import zipfile

import numpy as np

from scripts import spot_edge_archives as a
from scripts import spot_edge_model as model
from scripts import spot_edge_train as trainer
from scripts import spot_flow_archives as fa
from scripts import spot_flow_data as d
from scripts import spot_flow_eval as benchmark
from scripts import spot_flow_train as teacher
from scripts import spot_model_store as store
from scripts import spot_netprofit_data as data

require = store.require


def payload(url, inventory, rate=False):
    f = a.file_for(url)
    fa.verify(f, inventory[url])
    with zipfile.ZipFile(f) as zf:
        items = zf.infolist()
        require(
            len(items) == 1 and items[0].filename == f.stem + ".csv" and items[0].file_size <= 18_000_000,
            "unexpected archive",
        )
        with zf.open(items[0]) as src:
            if rate:
                require(
                    src.readline().strip() == b"calc_time,funding_interval_hours,last_funding_rate",
                    "invalid funding file",
                )
            return np.loadtxt(src, delimiter=",", comments=None)


def candle(rows, m):
    n = d.size(m)
    origin = d.rd.start(m)
    bars = d.rd.timeline(rows, n, origin, d.MINUTE)
    ok = (((rows[:, 0] - origin) % d.MINUTE) == 0) & (rows[:, 6] == rows[:, 0] + d.MINUTE - 1)
    require((rows[:, 10] <= rows[:, 7]).all() and (rows[:, 8] % 1 == 0).all(), "bad volume")
    tape = np.full((n, 3), np.nan)
    tape[((rows[ok, 0] - origin) / d.MINUTE).astype(int)] = rows[ok][:, [7, 10, 8]]
    return bars, tape


def funding(rows, m):
    expected = d.rd.start(m) + np.arange(0, d.size(m), 480) * d.MINUTE
    require(
        rows.shape == (len(expected), 3)
        and np.isfinite(rows).all()
        and (rows[:, 1] == 8).all()
        and (np.abs(rows[:, 0] - expected) < d.MINUTE).all()
        and (np.diff(rows[:, 0]) > 0).all(),
        "bad funding chronology",
    )
    return rows[:, [0, 2]]


def context(pair, m):
    hourly = pair.reshape(-1, 60, 2)
    prices = hourly[:, -1].copy()
    prices[~np.isfinite(hourly).all(axis=(1, 2))] = np.nan
    x, states, valid = d.ctx.context(prices)
    return {"x": x, "state": states, "valid": valid, "price": prices}, d.rd.start(m) - 192 * d.HOUR


def features(bars, tape, rates, hours, h0, m, bundle, coef):
    t, stamps, slots, stats = d.grid(bars, m, h0, hours, False)
    d.re.causal_check(hours, slots, stamps, h0)
    x, scale = d.rd.past_features(bars, t)
    d.rd.verify_past(bars, t, x, scale, True)
    aug = d.rt.augments(hours, bundle["macro"])[slots]
    states = hours["state"][slots].repeat(8)
    values = d.re.predict(x, scale, states, aug, bundle, coef)
    flow = d.ff.features(bars, tape, t, stamps, rates)
    for j in np.unique([0, len(t) // 2, len(t) - 1]):
        end = t[j] + 1
        known = tuple(r[r[:, 0] <= stamps[j] - d.HOUR] for r in rates)
        cut = d.ff.features(bars[:end], tape[:end], t[j : j + 1], stamps[j : j + 1], known)
        require(np.array_equal(cut[0], flow[j]), "future flow data")
    return t, stamps, values, d.pack(x, scale, aug, values, flow), scale, stats


def decide(v, X, scale, parents, candidate, arms):
    benchmark.attach(v, X, scale, parents)
    members, bias = candidate
    eligible = model.investible(len(scale))
    pred = trainer.forecast(members, teacher.transform(X, parents[0], "flow"), scale)
    choices = model.select(pred, bias, eligible)
    v.update({"edge_" + k: value for k, value in choices.items()})
    v["eligible"] = eligible
    for arm in arms:
        v[arm + "_flag"] = v[arm + "_flag"] & eligible
        require(not v[arm + "_flag"][~eligible].any(), "context trade")
    return v


def realize(bars, t, stamps, v):
    # Price t is closed before inference. Mark entry at t+1 and exit at t+241.
    require(
        np.all(t >= 1440)
        and np.all(t + 241 < len(bars))
        and (np.diff(t) >= 240).all()
        and np.all(np.diff(stamps) == np.diff(t) * d.MINUTE),
        "incomplete decision interval",
    )
    paths = bars[t[:, None] + np.arange(1, 242)]
    require(np.isfinite(paths).all() and np.all(paths > 0), "outcome missing")
    v.update(
        timestamp=stamps.repeat(8),
        truth=((paths[:, -1] / paths[:, 0] - 1) * 1e4).ravel(),
        drop=(paths[:, 1:].min(1) <= paths[:, 0] * 0.995).ravel(),
    )
    return paths


def blocks(p, archive):
    require(p == a.plan(), "protocol changed")
    candidate = trainer.load_model(p)
    parents = trainer.members(p)
    bundle, coef = d.frozen(fa.plan())
    inventory = {row["url"]: row for row in archive["files"]}

    def read(asset, m):
        return candle(payload(data.archive.archive_url(asset, m), inventory), m)

    warm = np.column_stack([read(s, p["context_warmup"][0])[0][-8 * 1440 :] for s in fa.RATES])
    for m in p["holdout"]:
        data.yield_for_desk()
        rows = [read(s, m) for s in p["assets"]]
        bars = np.column_stack([v[0] for v in rows])
        tape = np.stack([v[1] for v in rows], axis=1)
        pair = bars[:, [2, 4]]
        hours, h0 = context(np.vstack([warm, pair]), m)
        warm = pair[-8 * 1440 :].copy()
        rates = tuple(funding(payload(fa.funding(s, m), inventory, True), m) for s in fa.RATES)
        t, stamps, v, X, scale, stats = features(bars, tape, rates, hours, h0, m, bundle, coef)
        decide(v, X, scale, parents, candidate, p["arms"])
        paths = realize(bars, t, stamps, v)
        stats.update(funding_rows=[len(r) for r in rates], eligible_rows=int(v["eligible"].sum()))
        yield m, (stamps, paths, v, tuple(p["arms"])), stats
