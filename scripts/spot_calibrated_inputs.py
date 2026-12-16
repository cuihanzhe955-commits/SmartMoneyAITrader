"""Pinned development data for split-payoff transfer. Never loads evaluation months."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_archives as old
from scripts import spot_patch_features as features
from scripts import spot_patch_train as pre

ROOT = Path("artifacts/dec15-calibrated-v1")
LOCK = "b4e1ecbc818d478b11c0f42123b3eebf8ffd1972c6338ab3fb7ab65ea26247de"
DEV = Path("artifacts/dec14-netprofit-v1/public")
check = store.require


def validate(p):
    original = old.plan()
    phases = [p[k] for k in ("previous", "additional", "select", "calibration", "context_warmup", "holdout")]
    dates = [m for split in phases for m in split]
    check(all(phases) and sorted(set(dates)) == dates, "training, validation and test must be chronological")
    check(p["previous"] == original["fit"] and p["paired_pre"] == original["seeds"], "wrong teacher")
    check(
        all(p[k] == original[k] for k in ("assets", "targets", "train_assets", "costs", "permissions")),
        "protocol drift",
    )
    check(set(p["targets"]).isdisjoint(p["train_assets"]) and not any(p["permissions"].values()), "scope")
    expected = {f"{s}-1m-{m}.zip" for s in p["train_assets"] for split in phases[1:4] for m in split}
    check(set(p["history"]) == expected and p["batch"] % 8 == 0, "development data mismatch")
    check(
        tr.FEE * 1e4 == p["costs"]["fee_bps_each"]
        and tr.SLIP * 1e4 == p["costs"]["slip_bps_each"]
        and tr.SLIP * 2e4 == p["costs"]["stress_slip_bps_each"],
        "unexpected costs",
    )


def plan():
    path = store.safe_path(ROOT / "protocol.json")
    check(store.digest(path) == LOCK, "frozen plan changed")
    p = old.fa.read(path)
    validate(p)
    for k, h in p["origins"].items():
        check(store.digest(store.safe_path(k)) == h, "dependency changed: " + k)
    return p


def dev_read(p, symbol, month):
    name = f"{symbol}-1m-{month}.zip"
    check(name in p["history"], "undeclared development archive")
    f = store.safe_path(DEV / name)
    check(
        store.digest(f)
        == p["history"][name]
        == old.ds.archive.checksum(store.safe_path(f.with_suffix(".zip.CHECKSUM")).read_bytes(), name),
        "input integrity",
    )
    with zipfile.ZipFile(f) as z:
        items = z.infolist()
        check(
            len(items) == 1 and items[0].filename == f.stem + ".csv" and items[0].file_size <= 18_000_000,
            "unexpected member",
        )
        with z.open(items[0]) as csv:
            values = np.loadtxt(csv, delimiter=",", comments=None)
    return old.market.candle(values, month)


def sample(bars, tape, month, *, mask_train):
    hourly, decisions = features.grids(bars, tape)
    check(len(decisions) >= 1 and np.all(np.diff(decisions) >= 240), "development grid")
    x = features.patches(bars, tape, decisions)
    gross, drop = features.label(bars, decisions)
    origin = old.market.d.rd.start(month)
    times = origin + (decisions + 1) * 60000
    check(times[-1] + 241 * 60000 <= origin + len(bars) * 60000 and times[0] > origin, "boundary leak")
    for j in {0, len(times) // 2, len(times) - 1}:
        end = decisions[j] + 1
        cut = features.patches(bars[:end], tape[:end], decisions[j : j + 1])
        check(np.array_equal(cut, x[j * 8 : (j + 1) * 8]), "noncausal training input")
    meta = {
        "first": int(times[0]),
        "last": int(times[-1]),
        "labels": len(times),
        "hourly": len(hourly) if mask_train else 0,
    }
    return (
        (x, gross, drop, times.repeat(8)),
        features.patches(bars, tape, hourly) if mask_train else None,
        meta,
    )


def matrix(p):
    validate(p)
    norm = pre.validated()["data"]["norm"]
    parent = old.plan()
    data, count, ssl = {}, {}, []
    for split in ("previous", "additional", "select", "calibration"):
        blocks = []
        for m in p[split]:
            old.ds.yield_for_desk()
            rows = [
                old.read(parent, s, m) if split == "previous" else dev_read(p, s, m)
                for s in p["train_assets"]
            ]
            bars, tape = (np.stack(r, axis=1) for r in zip(*rows, strict=True))
            block, raw, stats = sample(bars, tape, m, mask_train=split == "additional")
            if raw is not None:
                ssl.append(raw)
            blocks.append(block)
            count[m] = stats
            print(split, m, stats["hourly"], stats["labels"], flush=True)
        data[split] = tuple(np.concatenate(items) for items in zip(*blocks, strict=True))
    x, gross, drop, _ = [
        np.concatenate(items) for items in zip(data["previous"], data["additional"], strict=True)
    ]
    y = np.column_stack([np.clip(gross / 150, -6, 6), gross > 0, tr.after_cost(gross, tr.SLIP) > 0, drop])
    arrays = {
        "hourly": features.normalize(np.concatenate(ssl), norm),
        "supervised": features.normalize(x, norm),
        "labels": y.astype(np.float32),
    }
    for split in ("select", "calibration"):
        x, gross, drop, times = data[split]
        keep = ~np.isin(np.arange(len(x)) % 8, [2, 4])
        arrays[split] = features.normalize(x[keep], norm)
        arrays[split + "_truth"] = gross[keep]
        arrays[split + "_drop"] = drop[keep]
        arrays[split + "_stamp"] = times[keep]
    check(all(np.isfinite(a).all() for a in arrays.values()), "nonfinite training data")
    meta = {
        "norm": norm,
        "months": count,
        "rows": {k: len(v) for k, v in arrays.items()},
        "sha256": {
            k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in arrays.items()
        },
    }
    return arrays, meta


if __name__ == "__main__":
    _, report = matrix(plan())
    print("validated", report["rows"], store.sha(store.encode(report)))
