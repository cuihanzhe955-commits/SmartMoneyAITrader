"""Twelve-hour targets from price paths. Prefix-only inputs include three days of order flow."""

import hashlib

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_patch_features as pf
from scripts import spot_severity_model as previous
from scripts import spot_tail_data as d

check = store.require
LOOKBACK = 4320
HOLD = 720
WIDTH = 208
MINUTE = 60000


def grid(bars, tape, phase):
    check(
        phase in ("fit", "select", "calibrate", "cross", "recent")
        and bars.ndim == 2
        and bars.shape[1] == 8
        and tape.shape == (*bars.shape, 3),
        "invalid data panel",
    )
    step = {"fit": 60, "select": 720, "calibrate": 720, "cross": 240, "recent": 240}[
        phase
    ]
    begin = 5760 if phase == "recent" else LOOKBACK + step
    idx = np.arange(begin - 1, len(bars) - HOLD - 1, step, dtype=np.int64)
    check(
        len(idx) > 0 and (phase != "recent" or len(bars) == 7200),
        "incomplete study period",
    )
    ok = np.isfinite(bars).all(1) & np.isfinite(tape).all((1, 2))
    missing = np.r_[0, np.cumsum(~ok)]
    picked = idx[missing[idx + HOLD + 2] == missing[idx - LOOKBACK]]
    check(
        len(picked) and (phase not in ("cross", "recent") or len(picked) == len(idx)),
        "missing blind minutes",
    )
    return picked


def features(bars, tape, idx, norm, origin):
    idx = pf._indices(bars, idx)
    check(
        idx[0] >= LOOKBACK
        and isinstance(origin, (int, np.integer))
        and origin > 0
        and origin % MINUTE == 0,
        "bad swing prefix",
    )
    daily = [
        np.ascontiguousarray(pf.patches(bars, tape, idx - lag))
        for lag in (0, 1440, 2880)
    ]
    x, scale4 = previous.inputs(daily[0], norm)
    scale = scale4 * np.sqrt(3.0)
    history = []
    for window in daily:
        u = window.astype(np.float64)
        r, vol, major, alpha, volume, flow = u.transpose(2, 0, 1)
        total = r.sum(1)
        variation = np.abs(r).sum(1)
        deviation = np.sqrt(np.square(vol).sum(1))
        quote = np.expm1(volume)
        imbal = np.sum(quote * flow, axis=1) / np.maximum(1.0, quote.sum(1))
        trajectory = np.column_stack([np.zeros(len(r)), np.cumsum(r, axis=1)])
        position = (trajectory[:, -1] - trajectory.min(1)) / np.maximum(
            1, np.ptp(trajectory, axis=1)
        )
        history.extend(
            [
                total / 500,
                major.sum(1) / 350,
                alpha.sum(1) / 450,
                total / np.maximum(1.0, variation),
                np.log1p(deviation / 250),
                position - 0.5,
                volume.mean(1) - 13,
                volume[:, -4:].mean(1) - volume.mean(1),
                imbal * 5,
                (total.reshape(-1, 8) > 0).mean(1).repeat(8) - 0.5,
            ]
        )
    clock = ((origin // MINUTE + idx + 1) % 10080).repeat(8)
    for period in (1440, 10080):
        phase = clock * (2 * np.pi / period)
        history.extend([np.sin(phase), np.cos(phase)])
    features = np.column_stack((x, np.column_stack(history).clip(-12, 12))).astype(
        np.float32
    )
    check(
        features.shape == (len(idx) * 8, WIDTH)
        and np.isfinite(features).all()
        and np.isfinite(scale).all()
        and (scale > 0).all(),
        "invalid swing features",
    )
    return np.ascontiguousarray(features), scale


def labels(bars, idx):
    idx = pf._indices(bars, idx)
    check(idx[-1] + HOLD + 1 < len(bars), "incomplete 12h label")
    path = bars[idx[:, None] + np.arange(1, HOLD + 2)].astype(np.float64, copy=False)
    check(np.isfinite(path).all() and (path > 0).all(), "invalid swing outcome")
    y = (1e4 * (path[:, -1] / path[:, 0] - 1)).ravel()
    adverse = (1e4 * (1 - path.min(1) / path[:, 0])).ravel()
    drop = adverse >= 50 - 1e-9
    return y, adverse, drop, previous.environment(y)


def matrix(p, norm):
    frozen = d.plan()
    check(
        p["train_assets"] == frozen["train_assets"]
        and [p["train_assets"][i] for i in (2, 4)] == ["BTCUSDT", "ETHUSDT"],
        "market anchors",
    )
    data, counts = {}, {}
    for phase in ("fit", "select", "calibrate"):
        check(p[phase] == frozen[phase], "changed split")
        frames = []
        for month in p[phase]:
            d.arch.ds.yield_for_desk()
            origin = d.arch.rd.start(month)
            source = [d.development(frozen, s, month) for s in p["train_assets"]]
            bars, tape = (np.stack(a, axis=1) for a in zip(*source, strict=True))
            idx = grid(bars, tape, phase)
            x, s = features(bars, tape, idx, norm, origin)
            j = len(idx) // 2
            stop = idx[j] + 1
            a, b = features(bars[:stop], tape[:stop], idx[j : j + 1], norm, origin)
            check(
                np.array_equal(a, x[8 * j : 8 * j + 8])
                and np.array_equal(b, s[8 * j : 8 * j + 8]),
                "future feature dependency",
            )
            y, adverse, drop, regime = labels(bars, idx)
            clock = (origin + (idx + 1) * MINUTE).repeat(8)
            frames.append((x, s, y, adverse, drop, clock, regime))
            counts[month] = {
                "rows": len(y),
                "grid": len(idx),
                "events": int((adverse >= 300 - 1e-9).sum()),
            }
            print("rows", phase, month, counts[month], flush=True)
        data[phase] = tuple(np.concatenate(col) for col in zip(*frames, strict=True))
        t = data[phase][5].reshape(-1, 8)
        check(
            (t == t[:, :1]).all()
            and (np.diff(t[:, 0]) >= (60 if phase == "fit" else 720) * MINUTE).all(),
            "group timing",
        )
    check(
        data["fit"][5][-1] + 721 * MINUTE < data["select"][5][0]
        and data["select"][5][-1] + 721 * MINUTE < data["calibrate"][5][0]
        and data["calibrate"][5][-1] + 721 * MINUTE < d.arch.rd.start(p["months"][0]),
        "label crosses split",
    )
    hashes = {
        k: [
            hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in batch
        ]
        for k, batch in data.items()
    }
    fit = data["fit"]
    scope = ~np.isin(np.arange(len(fit[2])) % 8, [2, 4])
    prior = {
        "extreme": float((fit[3][scope] >= 300 - 1e-9).mean()),
        "up": float((fit[2][scope] > 0).mean()),
        "market": (np.bincount(fit[6][::8], minlength=3) / len(fit[6][::8])).tolist(),
    }
    return data, {
        "rows": {k: len(batch[0]) for k, batch in data.items()},
        "sha256": hashes,
        "norm": norm,
        "months": counts,
        "prior": prior,
    }
