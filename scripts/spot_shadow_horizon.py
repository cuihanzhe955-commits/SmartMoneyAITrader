"""Four-hour, cost-aware diagnostic with no trading capability. Held-out marks are never read in training."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_gpu as gpu, spot_shadow_horizon_data as data
from scripts.spot_shadow_train import Capacity

ROOT = data.ROOT


def train(dest):
    from scripts.weekly_learning_model import gpu_room

    p = data.plan()
    folder = ROOT / "inputs"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    ds.check(
        receipt["protocol"] == data.LOCK
        and receipt["builder"] == ds.digest(data.__file__)
        and set(receipt["months"]) == set(p["training"]),
        "different training panel",
    )
    for m, q in receipt["months"].items():
        ds.check(ds.digest(folder / (m + ".npy")) == q["sha256"], "feature digest mismatch")
    start = ds.ms()
    room = Capacity(gpu_room)
    room.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    ds.check(torch.cuda.is_available(), "CUDA required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.12)
    dest.mkdir(exist_ok=False)
    x = gpu.dataset(torch, folder, receipt, p["training"], room)
    samples = x[:640, :64].cpu().numpy().copy()
    records = []
    for seed in p["seeds"]:
        room.poll(force=True)
        torch.manual_seed(seed)
        model = gpu.network(torch).to("cuda")
        curve = gpu.train_member(torch, model, x, p, room)
        _, rec = gpu.dump(torch, dest, seed, model, curve, samples, False)
        records.append(rec)
        del model
    report = dict(
        protocol=data.LOCK,
        trainer=ds.digest(__file__),
        source=ds.digest(data.__file__),
        shared_model=ds.digest(gpu.__file__),
        input_sha=ds.digest(folder / "receipt.json"),
        started=start,
        finished=ds.ms(),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        members=records,
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
        pauses=room.paused,
        train_windows=len(x),
    )
    print("4h sealed", ds.save(dest / "model.json", report), flush=True)


def load(dest):
    p = data.plan()
    report = json.loads((dest / "model.json").read_bytes())
    ds.check(
        report["protocol"] == data.LOCK
        and report["source"] == ds.digest(data.__file__)
        and report["trainer"] == ds.digest(__file__)
        and report["shared_model"] == ds.digest(gpu.__file__)
        and report["input_sha"] == ds.digest(ROOT / "inputs/receipt.json")
        and [v["seed"] for v in report["members"]] == p["seeds"],
        "trained model changed",
    )
    members = []
    for node in report["members"]:
        f = dest / f"gpu-{node['seed']}.npz"
        ds.check(
            f.name == node["file"] and not f.is_symlink() and ds.digest(f) == node["sha256"],
            "altered ensemble",
        )
        with np.load(f, allow_pickle=False) as package:
            members.append(dict(package))
    return members


def predict(models, matrix, scale):
    ds.check(
        len(models) > 0 and scale.shape == (len(matrix),) and np.all((scale >= 5) & (scale <= 600)),
        "bad horizon shape",
    )
    # As in the training objective, convert normalized returns back into basis points for this horizon.
    raw = np.stack([gpu.forward(m, matrix) for m in models]).astype(np.float64)
    point = np.clip(raw[:, :, 0], -5, 5) * scale
    up = 1 / (1 + np.exp(-np.clip(raw[:, :, 1], -30, 30)))
    loss = 1 / (1 + np.exp(-np.clip(raw[:, :, 4], -30, 30)))
    return point.mean(axis=0), point.std(axis=0), up.mean(axis=0), loss.mean(axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True)
    args = parser.parse_args()
    ds.check(args.dest.isascii() and args.dest.isalnum() and len(args.dest) < 24, "unsafe folder")
    train(ROOT / args.dest)
