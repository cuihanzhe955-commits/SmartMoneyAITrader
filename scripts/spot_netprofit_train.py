"""Portfolio utility and calibrated-unit forecasts, without any order or account connection."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

from scripts import spot_netprofit_data as data
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_gpu as gpu
from scripts import spot_shadow_horizon as parent
from scripts import spot_shadow_horizon_score as price
from scripts.spot_shadow_train import Capacity

FEE = 0.001
SLIP = 0.0015
ENTRY = (1 + SLIP) * (1 + FEE)
FACTOR = (1 - SLIP) * (1 - FEE) / ENTRY
BREAK_EVEN = (1 / FACTOR - 1) * 1e4
WIDTH = len(data.ASSETS)
check = ds.check


def after_cost(gross_bp, slip):
    """Basis points of base cash employed. Stress keeps the same units, including the costlier entry."""
    return (
        gross_bp * (1 - slip) * (1 - FEE) + 1e4 * ((1 - slip) * (1 - FEE) - (1 + slip) * (1 + FEE))
    ) / ENTRY


def utility(torch, logits, gross_bp):
    # Basket members with a common timestamp must remain contiguous during training.
    base = after_cost(gross_bp, SLIP)
    stress = after_cost(gross_bp, 2 * SLIP)
    weighted = 0.75 * base + 0.25 * stress
    net = (logits.sigmoid() * weighted).reshape(-1, WIDTH).mean(1) / 100
    return (net - 0.20 * torch.relu(-net)).mean()


def loss(torch, output, rows):
    f = torch.nn.functional
    y = rows[:, 65]
    scale = rows[:, 64]
    target = (after_cost(y, SLIP) - after_cost(0.0, SLIP)) / scale
    residual = output[:, 0]
    # No clipping of the realized gross/net label in the direct utility term.
    return (
        -utility(torch, output[:, 1], y)
        + 0.30 * f.smooth_l1_loss(residual, target)
        + 0.05 * f.mse_loss(residual, target)
        + 0.15 * f.binary_cross_entropy_with_logits(output[:, 2], (after_cost(y, SLIP) > 0).float())
        + 0.10 * f.binary_cross_entropy_with_logits(output[:, 3], (y > 0).float())
        + 0.10 * f.binary_cross_entropy_with_logits(output[:, 4], rows[:, 66])
    )


def pack(torch, rows):
    return torch.cat([rows[:, :64], torch.log1p(rows[:, 64:65]) / 5], dim=1)


def network(torch):
    nn = torch.nn
    return nn.Sequential(nn.Linear(65, 160), nn.SiLU(), nn.Linear(160, 80), nn.SiLU(), nn.Linear(80, 5))


def portable(member, x, scale):
    check(
        x.shape == (len(scale), 64)
        and scale.ndim == 1
        and len(x) > 0
        and np.isfinite(x).all()
        and ((scale >= 5) & (scale <= 600)).all(),
        "net features",
    )
    h = np.column_stack((x, np.log1p(scale) / 5)).astype(np.float32)
    for k in ("0", "2", "4"):
        h = h @ member[k + ".weight"].T + member[k + ".bias"]
        if k != "4":
            h = h / (1 + np.exp(-h.clip(-60, 60)))
    check(h.shape == (len(x), 5) and np.isfinite(h).all(), "invalid output")
    return h


def decisions(raw, scale):
    check(
        raw.ndim == 3
        and len(raw) > 0
        and raw.shape[1:] == (len(scale), 5)
        and scale.ndim == 1
        and np.isfinite(raw).all()
        and ((scale >= 5) & (scale <= 600)).all(),
        "invalid decision inputs",
    )
    net = raw[:, :, 0].astype(np.float64) * scale + after_cost(0.0, SLIP)
    buy, pay, up, down = (1 / (1 + np.exp(-raw[:, :, 1:].astype(np.float64).clip(-40, 40)))).mean(0).T
    point = net.mean(axis=0)
    std = net.std(axis=0)
    # Volume, prediction dispersion and eligibility are frozen; there is no minimum trade quota.
    accept = (point > std) & (buy > 0.5) & (up > 0.5)
    return {
        "pred": (point - after_cost(0.0, SLIP)) / FACTOR,
        "sd": std / FACTOR,
        "up": up,
        "loss": down,
        "buy": buy,
        "net": point,
        "net_sd": std,
        "prob_beats_cost": pay,
        "flag": accept,
    }


def net_forecast(nets, data_x, scale):
    return decisions(np.stack([portable(m, data_x, scale) for m in nets]), scale)


def legacy_forecast(nets, data_x, scale):
    mu, sd, up, risk = parent.predict(nets, data_x, scale)
    return {
        "pred": mu,
        "sd": sd,
        "up": up,
        "loss": risk,
        "net": after_cost(mu, SLIP),
        "flag": price.choose(mu, sd, up),
    }


class Room(Capacity):
    def poll(self, *, force=False):
        data.yield_for_desk()
        super().poll(force=force)


def prepare_cuda():
    from scripts.weekly_learning_model import gpu_room

    room = Room(gpu_room)
    room.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    check(torch.cuda.is_available(), "CUDA required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.15)
    return torch, room


def fit_member(torch, net, train, p, room):
    check(len(train) % WIDTH == 0 and p["batch"] % WIDTH == 0, "broken decision groups")
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=0.01, foreach=False)
    groups = train.reshape(-1, WIDTH, 67)
    history = []
    for _ in range(p["epochs"]):
        perm = torch.randperm(len(groups), device=train.device)
        total = torch.zeros((), device=train.device)
        for j, idx in enumerate(perm.split(p["batch"] // WIDTH)):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            rows = groups.index_select(0, idx).reshape(-1, 67)
            opt.zero_grad(set_to_none=True)
            value = loss(torch, net(pack(torch, rows)), rows)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
            opt.step()
            total += value.detach() * len(rows)
        score = total.item() / len(train)
        check(math.isfinite(score), "nonfinite epoch")
        history.append(score)
    return history


def store_member(torch, net, folder, seed, curve, probe, legacy):
    net.eval()
    state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    with torch.inference_mode():
        pred = net(probe[:, :64] if legacy else pack(torch, probe)).cpu().numpy()
    values = probe.cpu().numpy()
    ref = gpu.forward(state, values[:, :64]) if legacy else portable(state, values[:, :64], values[:, 64])
    gap = float(abs(ref - pred).max())
    check(gap < 0.0001, "GPU and exported weights disagree")
    f = folder / f"{seed}.npz"
    with f.open("xb") as fd:
        np.savez(fd, **state)
    return {"seed": seed, "file": f.name, "sha256": ds.digest(f), "curve": curve, "parity": gap}


def fit(p, torch, room, src, receipt, role, legacy=False):
    check(role in ("fit", "recent_fit") and (not legacy or role == "fit"), "invalid vintage")
    dates = p[role]
    check(
        sorted(receipt["months"]) == dates
        and all(q["n"] % WIDTH == 0 for q in receipt["months"].values()),
        "wrong split",
    )
    check(max(dates) < min(p["primary"] if role == "fit" else p["recent_days"]), "future training")
    for month, entry in receipt["months"].items():
        check(ds.digest(Path(src) / (month + ".npy")) == entry["sha256"], "matrix altered")
    seeds = p["old_seeds"] if legacy else p["seeds"]
    if legacy:
        check(seeds == data.hd.plan()["seeds"], "control mismatch")
    folder = data.ROOT / "models" / ("legacy-refit" if legacy else role)
    folder.mkdir(exist_ok=False)
    started = ds.ms()
    train = gpu.dataset(torch, src, receipt, dates, room)
    check(train.is_cuda and bool(((train[:, 64] >= 5) & (train[:, 64] <= 600)).all()), "CUDA data error")
    print("training", folder.name, len(train), torch.cuda.get_device_name(0), flush=True)
    models = []
    for seed in seeds:
        room.poll(force=True)
        torch.manual_seed(seed)
        net = (gpu.network(torch) if legacy else network(torch)).cuda()
        curve = (
            gpu.train_member(torch, net, train, data.hd.plan(), room)
            if legacy
            else fit_member(torch, net, train, p, room)
        )
        models.append(store_member(torch, net, folder, seed, curve, train[:640], legacy))
        print(
            "sealed member",
            folder.name,
            seed,
            "of",
            len(seeds),
            "elapsed",
            round((ds.ms() - started) / 1000, 2),
            flush=True,
        )
        del net
    record = {
        "seeds": seeds,
        "legacy": legacy,
        "role": role,
        "training": dates,
        "n": len(train),
        "source": ds.digest(__file__),
        "inputs": ds.digest(src / "receipt.json"),
        "protocol": data.LOCK,
        "started": started,
        "finished": ds.ms(),
        "members": models,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "paused": room.paused,
    }
    del train
    torch.cuda.empty_cache()
    return ds.save(folder / "model.json", record)


def load_model(p, tag, digest):
    check(tag in ("legacy-refit", "fit", "recent_fit"), "unknown model")
    path = data.ROOT / "models" / tag
    f = path / "model.json"
    check(ds.digest(f) == digest, "model digest")
    rec = data.d.load_json(f)
    legacy = tag == "legacy-refit"
    role = "fit" if legacy else tag
    expected = p["old_seeds" if legacy else "seeds"]
    check(
        rec["legacy"] is legacy
        and rec["role"] == role
        and rec["training"] == p[role]
        and rec["protocol"] == data.LOCK
        and rec["source"] == ds.digest(__file__)
        and [m["seed"] for m in rec["members"]] == expected,
        "training mismatch",
    )
    models = []
    for node in rec["members"]:
        weights = path / f"{node['seed']}.npz"
        check(
            not weights.is_symlink()
            and weights.name == node["file"]
            and ds.digest(weights) == node["sha256"],
            "weights corrupted",
        )
        with np.load(weights, allow_pickle=False) as store:
            models.append(dict(store))
    return models
