"""GPU-only temporal challenger. No credentials, no sockets, no production writers."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

from scripts import spot_shadow_data as ds

np = ds.np
ROOT = ds.ROOT
DILATIONS = (1, 2, 4, 8)
BATCH = 2048
SCALES = (0.25, 0.50, 0.75, 1.0)


def scale_bp(x):
    return np.sqrt(25 + 500 * np.mean(x[:, :, 0] ** 2, axis=1)).clip(5, 120)


def numpy_forward(parameters, x):
    """The independent consumer does not need PyTorch or a GPU."""

    def linear(a, name):
        return a @ parameters[name + ".weight"].T + parameters[name + ".bias"]

    hidden = np.tanh(linear(x, "input_layer"))
    for k, d in enumerate(DILATIONS):
        now = hidden[:, d:]
        ctx = np.concatenate((now, hidden[:, :-d]), axis=2)
        hidden = (now + np.tanh(linear(ctx, f"blocks.{k}"))) * (2**-0.5)
    return linear(hidden[:, 0], "head")


def outputs(scores, scale):
    pred = scores[:, 0].clip(-5, 5) * scale
    p_up = 1 / (1 + np.exp(-scores[:, 1].clip(-30, 30)))
    neg = np.logaddexp(0, scores[:, 2]) * scale
    p_tail = 1 / (1 + np.exp(-scores[:, 3].clip(-30, 30)))
    return np.stack((pred, p_up, neg, p_tail), axis=1)


def predict(members, x):
    ds.check(x.shape[1:] == (ds.WIDTH, 8) and np.isfinite(x).all(), "invalid tensor")
    vol = scale_bp(x)
    forecasts = np.stack([outputs(numpy_forward(net, x), vol) for net in members])
    ds.check(np.isfinite(forecasts).all(), "nonfinite ensemble")
    return forecasts.mean(axis=0), forecasts[:, :, 0].std(axis=0)


def choose_scale(point, truth):
    """One predeclared chronological calibration; no fitting on tonight's quotes."""
    ds.check(
        point.ndim == truth.ndim == 1
        and len(truth) == len(point) > 0
        and np.isfinite(point).all()
        and np.isfinite(truth).all(),
        "bad calibration",
    )
    magnitude = max(1.0, float(np.abs(truth).mean()))
    rows = []
    for ratio in SCALES:
        residual = ratio * point - truth
        abs_error = float(np.abs(residual).mean())
        mse = float(np.mean(residual**2))
        rows.append(dict(ratio=ratio, mae_bp=abs_error, mse_bp2=mse, objective=abs_error + mse / magnitude))
    return min(rows, key=lambda r: r["objective"])["ratio"], rows


class Capacity:
    """Leave memory and compute for the user and desk; never change system power or clocks."""

    def __init__(self, probe):
        self.probe = probe
        self.next = self.paused = 0.0
        self.snapshots = []

    def poll(self, *, force=False):
        if not force and time.monotonic() < self.next:
            return
        start = time.monotonic()
        while True:
            ok, message = self.probe()
            self.snapshots.append([ds.ms(), ok, message])
            if ok:
                self.next = time.monotonic() + 3
                return
            if time.monotonic() - start > 180 or self.paused > 420:
                raise RuntimeError("not enough GPU headroom; no fallback or promotion")
            time.sleep(2)
            self.paused += 2


def network(torch, width):
    nn = torch.nn

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layer = nn.Linear(8, width)
            self.blocks = nn.ModuleList(nn.Linear(width * 2, width) for _ in DILATIONS)
            self.head = nn.Linear(width, 4)

        def forward(self, x):
            h = torch.tanh(self.input_layer(x))
            for layer, d in zip(self.blocks, DILATIONS):
                now = h[:, d:]
                pair = torch.cat((now, h[:, :-d]), dim=2)
                h = (now + torch.tanh(layer(pair))) * (2**-0.5)
            return self.head(h[:, 0])

    return TCN()


def criterion(torch, score, x, y):
    f = torch.nn.functional
    vol = (25 + 500 * x[:, :, 0].square().mean(dim=1)).sqrt().clamp(5, 120)
    z = (y / vol).clamp(-5, 5)
    direction = (torch.sign(y) + 1) / 2
    reg = f.smooth_l1_loss(score[:, 0], z) + 0.1 * f.mse_loss(score[:, 0], z)
    up = f.binary_cross_entropy_with_logits(score[:, 1], direction)
    risk = f.smooth_l1_loss(f.softplus(score[:, 2]), torch.relu(-z))
    # Label only, never the entry rule. Live testing uses the actual quote, cost and depth.
    tail = f.binary_cross_entropy_with_logits(score[:, 3], (y > 50).float())
    return reg + 0.60 * up + 0.35 * risk + 0.15 * tail


def month_tensors(torch, stage, months):
    flat, offsets, start = [], [], 0
    for month in months:
        arr = np.load(stage / (month + ".npy"), mmap_mode="r", allow_pickle=False)
        for arm in arr:
            flat.append(arm)
            offsets.append(np.arange(start + ds.WIDTH - 1, start + len(arm) - 5, dtype=np.int64))
            start += len(arm)
    x = torch.from_numpy(np.concatenate(flat)).to("cuda")
    indices = torch.from_numpy(np.concatenate(offsets)).to("cuda")
    ds.check(torch.isfinite(x[indices, -1]).all().item(), "missing labels")
    return x, indices


def micro_tensors(torch, stage, label):
    with np.load(stage / (label + ".npz"), allow_pickle=False) as d:
        return tuple(torch.from_numpy(d[k]).to("cuda") for k in ("x", "y"))


def fit(torch, net, xy, epochs, lr, room, bars):
    x, y = xy
    count = len(y)
    batch = BATCH if bars else 128
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    lag = torch.arange(1 - ds.WIDTH, 1, device="cuda")
    net.train()
    trace = []
    for epoch in range(epochs):
        perm = torch.randperm(count, device="cuda")
        loss_sum = torch.zeros((), device="cuda")
        for i, selection in enumerate(perm.split(batch)):
            if i % 16 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.003)  # yield between compute bursts on a shared laptop
            if bars:
                pos = y[selection]
                features = x[pos[:, None] + lag, :8]
                target = x[pos, 8]
            else:
                features, target = x[selection], y[selection]
            opt.zero_grad(set_to_none=True)
            loss = criterion(torch, net(features), features, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0, foreach=False)
            opt.step()
            loss_sum += loss.detach() * len(selection)
        value = loss_sum.item() / count
        ds.check(math.isfinite(value), "training diverged")
        trace.append(value)
        print("bar" if bars else "micro", epoch + 1, count, "%.6f" % value, flush=True)
    return trace


def diagnostic(torch, net, data, room):
    values, idx = data
    lag = torch.arange(1 - ds.WIDTH, 1, device="cuda")
    net.eval()
    predictions = []
    with torch.inference_mode():
        for pos in idx.split(BATCH):
            room.poll()
            x = values[pos[:, None] + lag, :8]
            vol = (25 + 500 * x[:, :, 0].square().mean(dim=1)).sqrt().clamp(5, 120)
            predictions.append(net(x)[:, 0].clamp(-5, 5) * vol)
        return torch.cat(predictions).cpu().numpy()


def metric(y, point):
    moving = y != 0
    return dict(
        n=len(y),
        mae_bp=float(np.abs(point - y).mean()),
        rmse_bp=float(np.sqrt(np.mean((point - y) ** 2))),
        correct=int((point * y > 0).sum()),
        moving=int(moving.sum()),
        zero_mae_bp=float(np.abs(y).mean()),
    )


def train(dest, stage_name="stage"):
    from scripts.weekly_learning_model import gpu_room

    p = ds.plan()
    model = p["model"]
    ds.check(
        stage_name.startswith("stage") and stage_name.isascii() and stage_name.replace("-", "").isalnum(),
        "invalid input run",
    )
    stage = ROOT / stage_name
    receipt = json.loads((stage / "receipt.json").read_bytes())
    ds.check(
        receipt["plan"] == ds.digest(ROOT / "plan.json") and receipt["source"] == ds.digest(ds.__file__),
        "input provenance changed",
    )
    expected = {m + ".npy" for m in p["training_months"] + p["reuse_diagnostic"]}
    ds.check(set(receipt["files"]) == expected | {"adapt.npz", "calibration.npz"}, "missing input digest")
    for name, checksum in receipt["files"].items():
        ds.check(Path(name).name == name and checksum == ds.digest(stage / name), "feature file changed")
    out = ROOT / dest
    out.mkdir(exist_ok=False)
    room = Capacity(gpu_room)
    room.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    ds.check(torch.cuda.is_available(), "NVIDIA CUDA required")
    torch.cuda.set_per_process_memory_fraction(0.14)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(
        started=ds.ms(),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        device="cuda",
        training_code=ds.digest(__file__),
        data_code=ds.digest(ds.__file__),
        plan=receipt["plan"],
        receipt=ds.digest(stage / "receipt.json"),
        members=[],
    )
    train_set = month_tensors(torch, stage, p["training_months"])
    held = month_tensors(torch, stage, p["reuse_diagnostic"])
    fine = micro_tensors(torch, stage, "adapt")
    cal = micro_tensors(torch, stage, "calibration")
    valid_x = cal[0].cpu().numpy()
    valid_y = cal[1].cpu().numpy()
    members, history = [], []
    print(report["gpu"], "samples", len(train_set[1]), "development", len(fine[1]), len(valid_y), flush=True)
    for seed in model["seeds"]:
        room.poll(force=True)
        torch.manual_seed(seed)
        net = network(torch, model["channels"]).to("cuda")
        result = {"seed": seed, "parameters": sum(n.numel() for n in net.parameters())}
        result["pretrain"] = fit(torch, net, train_set, model["pre_epochs"], 0.002, room, True)
        # This historical diagnostic never supplies gradients or chooses a seed.
        history.append(diagnostic(torch, net, held, room))
        result["adapt"] = fit(torch, net, fine, model["adapt_epochs"], 0.00035, room, False)
        net.eval()
        params = {k: t.detach().cpu().numpy() for k, t in net.state_dict().items()}
        members.append(params)
        with torch.inference_mode():
            mismatch = np.abs(numpy_forward(params, valid_x) - net(cal[0]).cpu().numpy())
        result["cpu_gpu_max_diff"] = float(mismatch.max())
        ds.check(result["cpu_gpu_max_diff"] < 1e-4, "prediction parity failed")
        result["file"] = f"member-{seed}.npz"
        with (out / result["file"]).open("xb") as fd:
            np.savez(fd, **params)
        result["sha256"] = ds.digest(out / result["file"])
        report["members"].append(result)
    ensemble, _ = predict(members, valid_x)
    alpha, grid = choose_scale(ensemble[:, 0], valid_y)
    report["scale"], report["grid"] = alpha, grid
    report["calibration"] = metric(valid_y, alpha * ensemble[:, 0])
    report["reused_candles_before_adaptation"] = metric(
        held[0][held[1], -1].cpu().numpy(), np.mean(history, axis=0)
    )
    report.update(
        finished=ds.ms(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        paused=room.paused,
        gpu_samples=room.snapshots,
    )
    key = ds.save(out / "model.json", report)
    ds.save(out / "sealed.json", dict(model=key, sealed=ds.ms()))
    print("sealed", key, "scale", alpha, "peak MiB", report["peak_allocated"] / 2**20, flush=True)


if __name__ == "__main__":
    import argparse

    arg = argparse.ArgumentParser(description="Offline CUDA training in a fresh output directory")
    arg.add_argument("--dest", default="candidate")
    arg.add_argument("--stage", default="stage")
    args = arg.parse_args()
    d = args.dest
    ds.check(d.isascii() and d.replace("-", "").isalnum(), "invalid run name")
    train(d, args.stage)
