"""Causal, gap-aware assembly. Missing instants disqualify a window for every model."""

from __future__ import annotations

import calendar
import zipfile
from datetime import UTC, datetime

import numpy as np

from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_regime_archives as archives
from scripts import spot_regime_context as ctx
from scripts import spot_shadow_data as ds

ROOT = archives.ROOT
check = ds.check
MINUTE = 60_000
HOUR = 60 * MINUTE


def start(m):
    return int(datetime.fromisoformat(m + "-01").replace(tzinfo=UTC).timestamp()) * 1000


def train_sources(p):
    return archives.sources({**p, "primary": [], "hours": p["pretrain"] + p["fit"] + p["calibration"]})


def seal_training(p):
    # The GPU must never be blocked by an unavailable out-of-sample download.
    records = []
    for u in train_sources(p):
        f = ROOT / "public" / u.rsplit("/", 1)[-1]
        seal = f.with_suffix(".zip.CHECKSUM")
        check(
            not f.is_symlink()
            and not seal.is_symlink()
            and ds.digest(f) == d.archive.checksum(seal.read_bytes(), f.name),
            "training archive invalid",
        )
        records.append({"url": u, "bytes": f.stat().st_size, "sha256": ds.digest(f)})
    out = ROOT / "train-inventory.json"
    d.archive.retain(out, ds.encode(records))
    return ds.digest(out)


def roster(p, manifest, full=False):
    f = ROOT / ("inventory.json" if full else "train-inventory.json")
    check(ds.digest(f) == manifest, "inventory changed")
    rows = d.d.load_json(f)
    check(
        [r["url"] for r in rows] == (archives.sources(p) if full else train_sources(p)), "wrong price cohorts"
    )
    return {r["url"]: r for r in rows}


def timeline(rows, n, origin, step):
    check(
        rows.ndim == 2 and rows.shape[1] == 12 and 0 < len(rows) <= n and np.isfinite(rows).all(),
        "malformed bars",
    )
    times = rows[:, 0]
    check(
        times[0] >= origin and times[-1] < origin + n * step and (np.diff(times) > 0).all(),
        "duplicate, reversed or out-of-month timestamp",
    )
    check(
        (rows[:, 3] > 0).all()
        and (rows[:, 3] <= np.minimum(rows[:, 1], rows[:, 4])).all()
        and (rows[:, 2] >= np.maximum(rows[:, 1], rows[:, 4])).all()
        and (rows[:, [5, 7, 8, 9, 10]] >= 0).all(),
        "invalid OHLCV",
    )
    # Some archive rows start off-grid or even close before opening. Do not
    # round timestamps, lengthen partial candles, or bridge them in any arm.
    whole = ((times - origin) % step == 0) & (rows[:, 6] == times + step - 1)
    check(whole.any(), "no complete candles")
    result = np.full(n, np.nan)
    result[((times[whole] - origin) / step).astype(np.int64)] = rows[whole, 4]
    return result


def fetch_local(inventory, asset, interval, m):
    u = archives.url(asset, interval, m)
    record = inventory[u]
    file = ROOT / "public" / u.rsplit("/", 1)[-1]
    seal = file.with_suffix(".zip.CHECKSUM")
    check(
        not file.is_symlink()
        and not seal.is_symlink()
        and file.stat().st_size == record["bytes"]
        and ds.digest(file) == record["sha256"] == d.archive.checksum(seal.read_bytes(), file.name),
        "archive mismatch",
    )
    with zipfile.ZipFile(file) as zf:
        members = zf.infolist()
        check(
            len(members) == 1
            and members[0].filename == file.stem + ".csv"
            and members[0].file_size <= 18_000_000,
            "invalid ZIP",
        )
        with zf.open(members[0]) as src:
            rows = np.loadtxt(src, delimiter=",", comments=None)
    step = HOUR if interval == "1h" else MINUTE
    n = calendar.monthrange(*map(int, m.split("-")))[1] * 24 * HOUR // step
    values = timeline(rows, n, start(m), step)
    used = int(np.isfinite(values).sum())
    if used < n:
        print("data gap", file.name, "absent", n - len(rows), "invalid", len(rows) - used, flush=True)
    return values


def macro(p, inventory, include_test=False):
    months = p["hours"] if include_test else p["pretrain"] + p["fit"] + p["calibration"]
    mats = []
    for m in months:
        d.yield_for_desk()
        mats.append(np.column_stack([fetch_local(inventory, s, "1h", m) for s in p["market"]]))
    values = np.concatenate(mats)
    x, state, valid = ctx.context(values)
    cutoff = (start(p["fit"][0]) - start(months[0])) // HOUR
    # Do not even construct macro labels from later observations.
    gross, has_target = ctx.market_targets(values[:cutoff])
    index = np.flatnonzero(has_target & valid[:cutoff])
    check(
        len(index) > 5000 and set(state[index]) == {-1, 0, 1} and np.isfinite(x[valid]).all(),
        "market coverage",
    )
    return {"x": x, "state": state, "valid": valid, "gross": gross[index], "train": index, "price": values}


def eligible(complete, times):
    # Closed interval [t-915,t+241]. Never stitch across even a one-minute hole.
    check(
        complete.ndim == 1
        and complete.dtype == bool
        and times.ndim == 1
        and np.issubdtype(times.dtype, np.integer)
        and (times >= 915).all()
        and (times + 241 < len(complete)).all(),
        "window bounds",
    )
    cnt = np.r_[0, np.cumsum(~complete)]
    return cnt[times + 242] == cnt[times - 915]


def schedule(bars, origin, hour0, hours, train):
    idx = np.arange(915, len(bars) - 241, 5) if train else np.arange(959, len(bars) - 241, 240)
    stamps = origin + (idx + 1) * MINUTE
    slots = ctx.context_indices(stamps, hour0)
    check(
        (slots >= 0).all()
        and (slots < len(hours["valid"])).all()
        and (hour0 + (slots + 1) * HOUR <= stamps - 15 * MINUTE).all(),
        "context timestamp outside bounds",
    )
    valid_bars = eligible(np.isfinite(bars).all(1), idx)
    valid_hour = hours["valid"][slots]
    keep = valid_bars & valid_hour
    stats = {
        "grid": len(idx),
        "available": int(keep.sum()),
        "minute_excluded": int((~valid_bars).sum()),
        "history_excluded": int((valid_bars & ~valid_hour).sum()),
        "missing": np.isnan(bars).sum(0).tolist(),
    }
    return idx[keep], stamps[keep], slots[keep], stats


def past_features(bars, t):
    # Vectorized form of spot_amplitude_forward.online. Each row has exactly 62 samples.
    levels = np.log(bars[t[:, None] + np.arange(-915, 1, 15)])
    moves = np.diff(levels, axis=1) * 1e4
    own = np.sqrt(np.mean(moves[:, -60:] ** 2, axis=1))
    peer = np.sqrt(np.mean(moves[:, :-1] ** 2, axis=1))
    columns = []
    for n in d.hd.gd.SPANS:
        gain = (levels[:, -1] - levels[:, -1 - n]) * 1e4
        vol = np.sqrt(np.mean(moves[:, -n:] ** 2, axis=1))
        downside = np.sqrt(np.mean(np.minimum(0, moves[:, -n:]) ** 2, axis=1))
        norm = gain / (np.sqrt(n) * (own + 1))
        columns.extend([norm, np.log1p(vol) / 3, downside / (own + 1)])
        for asset in ("BTCUSDT", "ETHUSDT"):
            i = d.ASSETS.index(asset)
            relative = (levels[:, -2, i] - levels[:, -2 - n, i]) * 1e4 / (np.sqrt(n) * (peer[:, i] + 1))
            columns.extend([np.broadcast_to(relative[:, None], gain.shape), norm - relative[:, None]])
        columns.append(vol / (own + 1))
    x = np.stack(columns, axis=2).clip(-8, 8).astype(np.float32).reshape(-1, 64)
    return x, np.sqrt(25 + 16 * own**2).clip(5, 600).ravel()


def verify_past(bars, t, x, scale, all_rows):
    ids = np.arange(len(t)) if all_rows else np.unique([0, len(t) // 2, len(t) - 1])
    check(len(t) > 0, "no valid grid")
    for i in ids:
        end = t[i]
        local = ev.past.online(bars[end - 915 : end + 1])
        sl = slice(ev.WIDTH * i, ev.WIDTH * (i + 1))
        check(
            np.array_equal(x[sl], local[0]) and np.allclose(scale[sl], local[1], atol=1e-8, rtol=0),
            "causal feature mismatch",
        )


def block(p, inventory, m, hours, role):
    check(role in ("fit", "calibration", "primary") and m in p[role], "wrong time split")
    d.yield_for_desk()
    bars = np.column_stack([fetch_local(inventory, s, "1m", m) for s in p["assets"]])
    origin = start(m)
    h0 = start(p["hours"][0])
    test = role == "primary"
    t, stamps, slots, stats = schedule(bars, origin, h0, hours, not test)
    check(len(t) > 0, "month has no feasible timestamps")
    x, scale = past_features(bars, t)
    verify_past(bars, t, x, scale, test)
    entry = bars[t + 1]
    target = (bars[t + 241] / entry - 1) * 1e4
    windows = np.lib.stride_tricks.sliding_window_view(bars, 240, axis=0)
    low = np.concatenate([windows[i + 2].min(-1) for i in np.array_split(t, max(1, len(t) // 400))])
    drop = (low <= entry * 0.995).ravel()
    mat = np.column_stack([x, scale, target.ravel(), drop])
    check(np.isfinite(mat).all() and (np.diff(stamps) > 0).all(), "invalid rows")
    paths = bars[t[:, None] + np.arange(1, 242)] if test else None
    return mat, stamps, slots, paths, stats


def counts(arr):
    return {str(v): int((arr == v).sum()) for v in (-1, 0, 1)}


def store(path, **kw):
    check(not path.is_symlink(), "unexpected link")
    if path.exists():
        with np.load(path, allow_pickle=False) as values:
            check(
                set(values.files) == set(kw) and all(np.array_equal(values[k], v) for k, v in kw.items()),
                "existing arrays changed",
            )
    else:
        with path.open("xb") as file:
            np.savez(file, **kw)
    return ds.digest(path)


def prepare():
    p = archives.plan()
    folder = ROOT / "inputs"
    check(not (folder / "receipt.json").exists() and not folder.is_symlink(), "already prepared")
    manifest = seal_training(p)
    inventory = roster(p, manifest)
    hours = macro(p, inventory)
    macro_file = store(folder / "macro.npz", **{k: v for k, v in hours.items() if k != "price"})
    rec = {
        "protocol": archives.LOCK,
        "inventory": manifest,
        "builder": ds.digest(__file__),
        "context_source": ds.digest(ctx.__file__),
        "macro": macro_file,
        "hours": len(hours["train"]),
        "states": counts(hours["state"][hours["train"]]),
        "years": {},
        "fit": {},
        "calibration": {},
    }
    year0 = start(p["hours"][0])
    for year in (2018, 2019, 2020):
        left = (start(str(year) + "-01") - year0) // HOUR
        right = (start(str(year + 1) + "-01") - year0) // HOUR
        idx = hours["train"]
        rec["years"][str(year)] = counts(hours["state"][idx[(idx >= left) & (idx < right)]])
    print("hourly training", rec["hours"], rec["years"], flush=True)
    for role in ("fit", "calibration"):
        for month in p[role]:
            mat, stamps, slots, _, stats = block(p, inventory, month, hours, role)
            digest = store(folder / (month + ".npz"), rows=mat.astype(np.float32), stamps=stamps, slots=slots)
            rec[role][month] = {
                **stats,
                "rows": len(mat),
                "sha256": digest,
                "states": counts(hours["state"][slots]),
            }
            print(role, month, stats["available"], "of", stats["grid"], flush=True)
    print("sealed", ds.save(folder / "receipt.json", rec), flush=True)


def receipt(p, expected):
    file = ROOT / "inputs/receipt.json"
    check(ds.digest(file) == expected, "different training data receipt")
    q = d.d.load_json(file)
    check(
        q["builder"] == ds.digest(__file__)
        and q["protocol"] == archives.LOCK
        and q["inventory"] == ds.digest(ROOT / "train-inventory.json")
        and q["context_source"] == ds.digest(ctx.__file__)
        and q["macro"] == ds.digest(ROOT / "inputs/macro.npz"),
        "lineage",
    )
    for role in ("fit", "calibration"):
        check(sorted(q[role]) == p[role], "wrong cohort")
        for m, info in q[role].items():
            check(
                info["sha256"] == ds.digest(ROOT / "inputs" / (m + ".npz"))
                and info["rows"] == info["available"] * 8,
                "different price input",
            )
    return q


def arrays(p, q, role):
    check(role in ("fit", "calibration"), "no holdout access")
    blocks = []
    for m in p[role]:
        f = ROOT / "inputs" / (m + ".npz")
        check(ds.digest(f) == q[role][m]["sha256"], "input changed")
        with np.load(f, allow_pickle=False) as part:
            rows, stamps, slots = part["rows"], part["stamps"], part["slots"]
        check(
            rows.shape == (len(stamps) * 8, 67)
            and np.isfinite(rows).all()
            and np.array_equal(ctx.context_indices(stamps, start(p["hours"][0])), slots)
            and (np.diff(stamps) > 0).all()
            and (stamps >= start(m)).all()
            and (
                stamps + 241 * MINUTE
                <= start(m) + calendar.monthrange(*map(int, m.split("-")))[1] * 24 * HOUR
            ).all(),
            "sample order or time",
        )
        blocks.append((rows, stamps, slots))
    return tuple(np.concatenate(col) for col in zip(*blocks, strict=True))


if __name__ == "__main__":
    prepare()
