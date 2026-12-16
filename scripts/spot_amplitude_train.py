"""Offline, deterministic CUDA training. Never uses the reserve or actual execution state."""

from __future__ import annotations

import math
import os
import time

import numpy as np

from scripts import spot_amplitude_data as d
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_gpu as gpu
from scripts import spot_shadow_horizon as old
from scripts import spot_shadow_horizon_data as hd
from scripts import spot_shadow_horizon_score as valuation
from scripts.spot_shadow_train import Capacity

BPS = (1 / valuation.cost_factor(valuation.FEE, valuation.SLIP) - 1) * 1e4
DEST = d.MODEL / "repeat-nine"
ARMS = ("old", "old_cal", "new_raw", "new")


def objective(torch, preds, batch):
    f = torch.nn.functional
    y = batch[:, 65]
    z = (y / batch[:, 64]).clamp(-5, 5)
    mu = preds[:, 0]
    # The extra term is active only on the positive side of a forecast.
    # A drop below zero cannot further reduce this term.
    excess = (mu.relu() - z.relu()).relu()
    return (
        f.smooth_l1_loss(mu, z)
        + 0.1 * f.mse_loss(mu, z)
        + 0.25 * f.smooth_l1_loss(excess, torch.zeros_like(excess))
        + 0.60 * f.binary_cross_entropy_with_logits(preds[:, 1], (y.sign() + 1) / 2)
        + 0.35 * f.smooth_l1_loss(f.softplus(preds[:, 2]), (-z).relu())
        + 0.15 * f.binary_cross_entropy_with_logits(preds[:, 3], (y > BPS).float())
        + 0.25 * f.binary_cross_entropy_with_logits(preds[:, 4], batch[:, 66])
    )


def fit(torch, train, seed, p, room):
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(64, 160), nn.SiLU(), nn.Linear(160, 80), nn.SiLU(), nn.Linear(80, 5)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=0.01, foreach=False)
    history = []
    for _ in range(p["epochs"]):
        total = torch.zeros((), device="cuda")
        order = torch.randperm(len(train), device="cuda")
        for j, rows in enumerate(order.split(p["batch"])):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            batch = torch.index_select(train, 0, rows)
            opt.zero_grad(set_to_none=True)
            loss = objective(torch, net(batch[:, :64]), batch)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            opt.step()
            total += loss.detach() * len(batch)
        mean = total.item() / len(train)
        ds.check(math.isfinite(mean), "invalid gradient update")
        history.append(mean)
    return net, history


def shrink(point, actual, scale):
    ds.check(
        point.ndim == 1
        and len(point) > 0
        and point.shape == scale.shape == actual.shape
        and np.isfinite([point, actual, scale]).all()
        and np.all((scale >= 5) & (scale <= 600)),
        "bad calibration",
    )
    x = point / scale
    y = np.clip(actual / scale, -5, 5)
    energy = float(x @ x)
    return float(np.clip((x @ y) / (1.25 * energy), 0, 1)) if energy else 0.0


def calibrate(p, nets):
    folds = []
    for m in p["calibration"]:
        ds.check(m in hd.plan()["development"], "calibration contamination")
        r = hd.panel(hd.prices(m, hd.plan()), p["assets"], False)
        folds.append((r["target"], r["scale"], *[old.predict(n, r["x"], r["scale"])[0] for n in nets]))
    truth, scale, ref, raw = [np.concatenate(col) for col in zip(*folds, strict=True)]
    return {"n": len(truth), "old": shrink(ref, truth, scale), "new": shrink(raw, truth, scale)}


def train():
    from scripts.weekly_learning_model import gpu_room

    p = d.protocol()
    folder = hd.ROOT / "inputs"
    receipt = d.load_json(folder / "receipt.json")
    ds.check(
        receipt["protocol"] == hd.LOCK
        and receipt["builder"] == ds.digest(hd.__file__)
        and set(receipt["months"]) == set(p["train"]),
        "training source mismatch",
    )
    for m, entry in receipt["months"].items():
        ds.check(ds.digest(folder / (m + ".npy")) == entry["sha256"], "training hash mismatch")
    ref = old.load(hd.ROOT / "six")
    start = ds.ms()
    room = Capacity(gpu_room)
    room.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    ds.check(torch.cuda.is_available(), "CUDA required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.15)
    matrix = gpu.dataset(torch, folder, receipt, p["train"], room)
    ds.check(matrix.is_cuda and bool((matrix[:, 64] >= 5).all()), "bad GPU batch")
    print(torch.cuda.get_device_name(0), str(torch.__version__), len(matrix), flush=True)
    sample = matrix[:640, :64].cpu().numpy().copy()
    DEST.mkdir(exist_ok=False)
    members, records = [], []
    for seed in p["seeds"]:
        room.poll(force=True)
        net, curve = fit(torch, matrix, seed, p, room)
        member, record = gpu.dump(torch, DEST, seed, net, curve, sample, False)
        members.append(member)
        records.append(record)
        del net
    del matrix
    torch.cuda.empty_cache()
    fitted = ds.ms()
    factors = calibrate(p, (ref, members))
    report = {
        "protocol": d.LOCK,
        "reference": p["old"],
        "trainer": ds.digest(__file__),
        "data": ds.digest(d.__file__),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.max_memory_reserved(),
        "pauses": room.paused,
        "members": records,
        "train_windows": sum(e["n"] for e in receipt["months"].values()),
        "calibration": factors,
        "started": start,
        "fitted": fitted,
        "ended": ds.ms(),
        "execution": "none",
    }
    print("trained", ds.save(DEST / "model.json", report), factors, flush=True)


def load():
    p = d.protocol()
    meta = d.load_json(DEST / "model.json")
    ds.check(
        meta["protocol"] == d.LOCK
        and meta["reference"] == p["old"]
        and meta["trainer"] == ds.digest(__file__)
        and meta["data"] == ds.digest(d.__file__)
        and [r["seed"] for r in meta["members"]] == p["seeds"],
        "trainer or model changed",
    )
    models = []
    for m in meta["members"]:
        path = DEST / f"gpu-{m['seed']}.npz"
        ds.check(
            m["file"] == path.name and not path.is_symlink() and ds.digest(path) == m["sha256"],
            "changed weights",
        )
        with np.load(path, allow_pickle=False) as saved:
            models.append(dict(saved))
    return old.load(hd.ROOT / "six"), models, meta["calibration"]


def forecast(bundle, matrix, scale):
    ref, members, c = bundle
    rows = {}
    for raw_arm, cal_arm, net, key in (("old", "old_cal", ref, "old"), ("new_raw", "new", members, "new")):
        mu, sd, up, risk = old.predict(net, matrix, scale)
        ds.check(np.isfinite(risk).all() and 0 <= c[key] <= 1, "invalid estimates")
        for name, factor in ((raw_arm, 1.0), (cal_arm, c[key])):
            point, spread = mu * factor, sd * factor
            rows[name] = {
                "pred": point,
                "sd": spread,
                "up": up,
                "loss": risk,
                "flag": valuation.choose(point, spread, up),
            }
    return rows


if __name__ == "__main__":
    train()
