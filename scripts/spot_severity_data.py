"""Causal training, validation, and calibration rows. No evaluation archives or private data."""

import hashlib

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_severity_model as model
from scripts import spot_tail_data as parent

check = store.require


def eligible_grid(bars, tape, training):
    """Hourly overlapping labels only for training. Selection and later rows are disjoint."""
    hourly, disjoint = parent.pf.grids(bars, tape)
    if not training:
        return disjoint
    grid = hourly[hourly + 241 < len(bars)]
    ok = np.isfinite(bars).all(1) & np.isfinite(tape).all((1, 2))
    bad = np.r_[0, np.cumsum(~ok)]
    return grid[bad[grid + 242] == bad[grid - 1440]]


def features(bars, tape, idx, norm):
    x, s = model.inputs(parent.pf.patches(bars, tape, idx), norm)
    for j in (0, len(idx) // 2, len(idx) - 1):
        stop = idx[j] + 1
        raw = parent.pf.patches(bars[:stop], tape[:stop], idx[j : j + 1])
        cut, scale = model.inputs(raw, norm)
        take = slice(8 * j, 8 * j + 8)
        check(
            np.array_equal(x[take], cut) and np.array_equal(s[take], scale),
            "input depends on future rows",
        )
    return x, s


def labeled(bars, idx):
    y, drop = parent.pf.label(bars, idx)
    adverse = parent.tail.adverse(bars, idx)
    env = model.environment(y)
    check(
        np.all(np.abs(adverse[(adverse >= 50) != drop] - 50) < 1e-7),
        "dip outcome disagreement",
    )
    return y, adverse, drop, env


def matrix(p, norm):
    frozen = parent.plan()
    check(
        p["train_assets"] == frozen["train_assets"]
        and [frozen["train_assets"][k] for k in (2, 4)] == ["BTCUSDT", "ETHUSDT"],
        "anchor drift",
    )
    data, counts = {}, {}
    for phase in ("fit", "select", "calibrate"):
        check(p[phase] == frozen[phase], "window mismatch")
        chunks = []
        for m in p[phase]:
            parent.arch.ds.yield_for_desk()
            files = [parent.development(frozen, s, m) for s in p["train_assets"]]
            bars, tape = (np.stack(v, axis=1) for v in zip(*files, strict=True))
            idx = eligible_grid(bars, tape, phase == "fit")
            check(len(idx) > 0 and (idx + 241 < len(bars)).all(), "bad grid")
            x, s = features(bars, tape, idx, norm)
            y, draw, drop, env = labeled(bars, idx)
            times = (parent.arch.rd.start(m) + (idx + 1) * 60000).repeat(8)
            use = (
                np.ones(len(x), bool)
                if phase == "fit"
                else ~np.isin(np.arange(len(x)) % 8, [2, 4])
            )
            chunks.append(tuple(v[use] for v in (x, s, y, draw, drop, times, env)))
            counts[m] = {
                "grid": len(idx),
                "rows": int(use.sum()),
                "events": int((draw[use] >= model.EXTREME - 1e-9).sum()),
            }
            print("rows", phase, m, counts[m], flush=True)
        data[phase] = tuple(np.concatenate(col) for col in zip(*chunks, strict=True))
    for phase, batch in data.items():
        width = 8 if phase == "fit" else 6
        t = batch[5].reshape(-1, width)
        check(
            np.all(t == t[:, :1])
            and np.all(np.diff(t[:, 0]) >= (60 if width == 8 else 240) * 60000),
            "misaligned time groups",
        )
    latest_train = data["fit"][5][-1] + 241 * 60000
    check(
        latest_train < data["select"][5][0]
        and data["select"][5][-1] + 241 * 60000 < data["calibrate"][5][0]
        and data["calibrate"][5][-1] + 241 * 60000
        < parent.arch.rd.start(p["panels"]["cross"]["months"][0]),
        "late label crosses split",
    )
    hashes = {
        phase: [
            hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in batch
        ]
        for phase, batch in data.items()
    }
    return data, {
        "rows": {k: len(v[0]) for k, v in data.items()},
        "sha256": hashes,
        "norm": norm,
        "months": counts,
    }
