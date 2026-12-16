"""Only the original fitting universe can enter this path. No holdout reads."""

import hashlib

import numpy as np

from scripts import spot_edge_model as control
from scripts import spot_flow_train as ft
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_archives as a
from scripts import spot_patch_features as features


def matrix(p):
    hourly, supervised, targets, cal, counts = [], [], [], [], {}
    for month in p["fit"] + p["calibration"]:
        a.ds.yield_for_desk()
        rows = [a.read(p, s, month) for s in p["train_assets"]]
        bars, tape = (np.stack(v, axis=1) for v in zip(*rows, strict=True))
        u, t = features.grids(bars, tape)
        gross, drop = features.label(bars, t)
        origin = a.market.d.rd.start(month)
        stamp = (origin + (t + 1) * 60000).repeat(8)
        counts[month] = {"hourly": len(u), "labels": len(t), "first": int(stamp[0]), "last": int(stamp[-1])}
        if month in p["fit"]:
            x = features.patches(bars, tape, u)
            hourly.append(x)
            supervised.append(x.reshape(len(u), 8, 24, 6)[np.searchsorted(u, t)].reshape(-1, 24, 6))
            targets.append(
                np.column_stack(
                    (np.clip(gross / 150, -6, 6), gross > 0, tr.after_cost(gross, tr.SLIP) > 0, drop)
                )
            )
        else:
            cal.append((features.patches(bars, tape, t), stamp, gross, drop))
        print("input", month, len(u), len(t), flush=True)
    ssl = np.concatenate(hourly)
    norm = {
        "mean": ssl.mean(axis=(0, 1), dtype=np.float64).tolist(),
        "std": ssl.std(axis=(0, 1), dtype=np.float64).clip(1e-6).tolist(),
    }
    train = np.concatenate(supervised)
    y = np.concatenate(targets).astype(np.float32)
    raw, stamps, gross, drop = (np.concatenate(v) for v in zip(*cal, strict=True))
    prior = a.market.d.arrays(a.fa.plan(), "calibration", ft.RECEIPT)
    use = np.isin(stamps, prior["stamp"])
    a.check(
        np.array_equal(stamps[use], prior["stamp"])
        and np.array_equal(gross[use], prior["truth"])
        and np.array_equal(drop[use], prior["drop"]),
        "calibration timestamps or outcomes differ",
    )
    cal_rows = {
        "stamp": prior["stamp"],
        "truth": prior["truth"],
        "old": prior["old"] & control.investible(len(prior["old"])),
    }
    x0, x1, x2 = [features.normalize(v, norm) for v in (ssl, train, raw[use])]
    a.check(all(np.isfinite(x).all() for x in (x0, x1, y, x2)), "nonfinite matrix")
    sig = {
        k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        for k, v in dict(ssl=x0, supervised=x1, labels=y, calibration=x2, **cal_rows).items()
    }
    info = {
        "norm": norm,
        "monthly": counts,
        "sha256": sig,
        "hourly": len(x0),
        "supervised": len(x1),
        "calibration": len(x2),
        "base_candidates": int(cal_rows["old"].sum()),
    }
    return x0, x1, y, x2, cal_rows, info


if __name__ == "__main__":
    data = matrix(a.plan())[-1]
    print({k: v for k, v in data.items() if k not in ("norm", "monthly", "sha256")})
