"""Frozen historical-analogue diagnostic for the Dec 15 holdout. Never submits orders."""

from pathlib import Path

import numpy as np

from scripts import spot_edge_train as export
from scripts import spot_model_store as store
from scripts import spot_tail_data as d

check = store.require
ROOT = d.ROOT / "analogy"
LOCK = "3f186490770dccb5fd3dc6a3443464836b97bd9e19443acaf91d388f4a713795"
DAY = 86_400_000
K = 64


def protocol():
    p = d.plan()
    f = store.safe_path(ROOT / "protocol.json")
    check(store.digest(f) == LOCK, "changed comparison plan")
    q = d.read(f)
    check(
        q["parent"] == d.LOCK
        and q["library"] == p["fit"]
        and q["calibration"] == p["calibrate"]
        and q["test"] == p["holdout"]
        and q["shadow_only"]
        and not any(q["permissions"].values()),
        "unbound comparison",
    )
    return p


def extract():
    """Construct the library solely from the same, verified development months as supervised training."""
    p = protocol()
    batches, meta = d.matrix(p)
    pilot = d.read(d.ROOT / "preflight.json")
    check(
        pilot["hashes"] == meta["sha256"] and pilot["rows"] == meta["rows"],
        "data hash mismatch",
    )
    x, _, y, draw, _, t = batches["fit"]
    idx = np.arange(len(t)) % 8
    take = ~np.isin(idx, [2, 4])
    data = {
        "x": x[take, 0, 6:],
        "t": t[take],
        "sym": idx[take],
        "adverse": draw[take],
        "gross": y[take],
        "cal_x": batches["calibrate"][0][:, 0, 6:],
        "cal_t": batches["calibrate"][-1],
    }
    return export.publish_npz(ROOT / "features.npz", data)


def library():
    protocol()
    file = store.safe_path(ROOT / "features.npz")
    check(
        store.digest(file)
        == "71a35498492217be8665b9402e56c5b360739d523389266d639d00d4997d8aa8",
        "changed development library",
    )
    with np.load(file, allow_pickle=False) as f:
        a = dict(f)
    check(
        a["x"].shape == (44496, 10)
        and a["cal_x"].shape == (6300, 10)
        and a["sym"].shape == (44496,)
        and set(a["sym"].tolist()) == {0, 1, 3, 5, 6, 7},
        "wrong symbol cohort",
    )
    check(
        a["t"].min() >= d.arch.rd.start("2020-10")
        and a["t"].max() + 241 * 60000 <= d.arch.rd.start("2024-05")
        and a["cal_t"].min() >= d.arch.rd.start("2025-04")
        and a["cal_t"].max() + 241 * 60000 <= d.arch.rd.start("2025-10"),
        "calendar drift",
    )
    return a


def design(x, t):
    """Chronological arrays, fixed robust feature geometry and one vote per UTC date."""
    check(
        x.ndim == 2
        and x.shape[1] == 10
        and len(x) >= K
        and t.shape == (len(x),)
        and np.isfinite(x).all()
        and t.dtype.kind in "iu"
        and (t >= 0).all()
        and (t[1:] >= t[:-1]).all(),
        "invalid reference chronology",
    )
    quart = np.quantile(x.astype(np.float64), [0.25, 0.5, 0.75], axis=0)
    median = quart[1]
    spread = np.maximum((quart[2] - quart[0]) / 1.349, 0.1)
    z = np.clip((x - median) / spread, -10, 10)
    days, offsets, counts = np.unique(t // DAY, return_index=True, return_counts=True)
    check(
        len(days) >= K and counts.max() <= 36,
        "insufficient distinct days or duplicate episodes",
    )
    return z, median, spread, offsets, counts


def query(a, x, t, batch=64):
    """Find the nearest example per day first, then select the nearest 64 days per query."""
    z, median, spread, starts, counts = design(a["x"], a["t"])
    check(
        x.ndim == 2
        and x.shape[1] == 10
        and t.shape == (len(x),)
        and len(x) > 0
        and np.isfinite(x).all()
        and t.dtype.kind in "iu"
        and int(t.min()) > int(a["t"].max()) + 241 * 60000
        and type(batch) is int
        and batch > 0,
        "lookahead or bad query",
    )
    check(
        a["adverse"].shape == (len(z),)
        and np.isfinite(a["adverse"]).all()
        and (a["adverse"] >= 0).all(),
        "invalid adverse data",
    )
    z2 = np.einsum("ij,ij->i", z, z)
    rows, distances = [], []
    for j in range(0, len(x), batch):
        y = np.clip((x[j : j + batch] - median) / spread, -10, 10)
        # Small, deterministic CPU batches. The GPU remains available to the primary job.
        sq = -2 * (y @ z.T)
        sq += z2
        sq += np.einsum("ij,ij->i", y, y)[:, None]
        daily = np.minimum.reduceat(sq, starts, axis=1)
        chosen = np.argsort(daily, axis=1, kind="stable")[:, :K]
        w = np.arange(len(y))[:, None]
        days_min = daily[w, chosen]
        base = starts[chosen]
        ranks = np.arange(counts.max())[None, None, :]
        slots = base[:, :, None] + np.minimum(ranks, counts[chosen][:, :, None] - 1)
        matches = sq[w[:, :, None], slots].argmin(axis=2)
        refs = base + matches
        check(np.array_equal(sq[w, refs], days_min), "incorrect nearest historical day")
        rows.append(refs)
        distances.append(np.sqrt(np.maximum(0, days_min)))
    idx = np.concatenate(rows)
    dis = np.concatenate(distances)
    votes = (a["adverse"][idx] >= 300 - 1e-9).mean(axis=1)
    return {"neighbor": idx, "distance": dis, "frequency": votes, "radius": dis[:, -1]}


def fit():
    a = library()
    q = query(a, a["cal_x"], a["cal_t"])
    config = {
        "protocol": LOCK,
        "parent": d.LOCK,
        "features": store.digest(ROOT / "features.npz"),
        "radius": float(np.quantile(q["radius"], 0.99)),
        "n": len(a["x"]),
        "k": K,
        "days": len(np.unique(a["t"] // DAY)),
        "calibration": len(q["radius"]),
        "implementation": store.digest(Path(__file__)),
    }
    store.publish_file(ROOT / "fitted.json", data=store.encode(config))
    print(config, flush=True)


def decision(p, neighbor, radius, limit, selected):
    """Shadow can withhold a decision, never create one or replace a rejected asset."""
    check(
        p.ndim == 1
        and all(v.shape == p.shape for v in (neighbor, radius, selected))
        and selected.dtype == bool
        and np.isfinite([p, neighbor, radius]).all()
        and np.isfinite(limit)
        and limit > 0
        and (radius >= 0).all()
        and all(((a >= 0) & (a <= 1)).all() for a in (p, neighbor)),
        "bad decision input",
    )
    probability = 0.75 * p + 0.25 * neighbor
    unknown = radius > limit
    keep = selected & ~unknown & (probability < 0.25)
    check(not (keep & ~selected).any(), "expanded execution set")
    return probability, unknown, keep


def ready():
    a = library()
    info = d.read(store.safe_path(ROOT / "fitted.json"))
    check(
        info["protocol"] == LOCK
        and info["features"] == store.digest(ROOT / "features.npz")
        and info["implementation"] == store.digest(Path(__file__)),
        "memory drift",
    )
    return a, info


if __name__ == "__main__":
    if not (ROOT / "features.npz").exists():
        extract()
    fit()
