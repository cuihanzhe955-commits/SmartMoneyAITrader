"""Re-fit both historical controls and the cost-aware second forecaster on one CUDA vintage."""

from __future__ import annotations

import math
import time

import numpy as np

from scripts import spot_consensus_data as data
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_gpu as gpu

check = ds.check
FAMILIES = ("legacy", "previous", "enhanced")
STRESS_FACTOR = (1 - 2 * tr.SLIP) * (1 - tr.FEE) / tr.ENTRY


def labels(torch, rows):
    check(
        rows.ndim == 2 and rows.shape[1] == 67 and len(rows) > 0 and len(rows) % tr.WIDTH == 0,
        "unaligned symbols",
    )
    scale = rows[:, 64]
    gross = rows[:, 65]
    stress = tr.after_cost(gross, 2 * tr.SLIP)
    residual = (stress - tr.after_cost(0.0, 2 * tr.SLIP)) / scale
    centered = stress.reshape(-1, tr.WIDTH)
    relative = (centered - centered.mean(1, keepdim=True)).reshape(-1) / scale
    return torch.stack(
        [
            residual.clamp(-5, 5),
            (gross > 0).float(),
            (stress > 0).float(),
            rows[:, 66],
            relative.clamp(-5, 5),
        ],
        dim=1,
    )


def objective(torch, out, target):
    f = torch.nn.functional
    flags = f.binary_cross_entropy_with_logits(out[:, 1:4], target[:, 1:4], reduction="none").mean(0)
    return (
        0.45 * f.smooth_l1_loss(out[:, 0], target[:, 0])
        + 0.20 * f.mse_loss(out[:, 0], target[:, 0])
        + 0.15 * flags[0]
        + 0.1 * (flags[1] + flags[2])
        + 0.1 * f.smooth_l1_loss(out[:, 4], target[:, 4])
    )


def fit_enhanced(torch, model, train, cfg, room):
    check(train.is_cuda and cfg["batch"] % tr.WIDTH == 0, "CUDA symbol groups required")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
    # Preserve 8-asset timestamps for peer labels before doing any shuffling.
    targets = labels(torch, train)
    check(bool(torch.isfinite(targets).all()), "invalid labels")
    groups = train.view(-1, tr.WIDTH, 67)
    grouped_y = targets.view(-1, tr.WIDTH, 5)
    history = []
    for _ in range(cfg["epochs"]):
        order = torch.randperm(len(groups), device="cuda")
        total = torch.zeros((), device=train.device)
        for j, index in enumerate(order.split(cfg["batch"] // tr.WIDTH)):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            b = groups.index_select(0, index).reshape(-1, 67)
            y = grouped_y.index_select(0, index).reshape(-1, 5)
            opt.zero_grad(set_to_none=True)
            loss = objective(torch, model(tr.pack(torch, b)), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"], foreach=False, error_if_nonfinite=True
            )
            opt.step()
            total += loss.detach() * len(b)
        avg = total.item() / len(train)
        check(math.isfinite(avg), "nonfinite loss")
        history.append(avg)
    return history


def one(torch, room, train, role, seed, p, folder, parent, legacy_config):
    check(role in FAMILIES and train.is_cuda, "unknown training role")
    room.poll(force=True)
    torch.manual_seed(seed)
    legacy = role == "legacy"
    model = (gpu.network(torch) if legacy else tr.network(torch)).to("cuda")
    if legacy:
        curve = gpu.train_member(torch, model, train, legacy_config, room)
    elif role == "previous":
        curve = tr.fit_member(torch, model, train, parent, room)
    else:
        curve = fit_enhanced(torch, model, train, p["optimizer"], room)
    result = tr.store_member(torch, model, folder, seed, curve, train[:640], legacy)
    del model
    return result


def fit(p, torch, room, receipt_hash, emit):
    q = data.receipt(p, receipt_hash)
    train = gpu.dataset(torch, data.ROOT / "inputs", q, sorted(q["months"]), room)
    check(train.is_cuda and bool(((train[:, 64] >= 5) & (train[:, 64] <= 600)).all()), "training data")
    parent, leg = d.plan(), d.hd.plan()
    folder = data.ROOT / "models"
    check(not folder.is_symlink() and not any(folder.iterdir()), "model artifacts exist")
    roster = {}
    count = 0
    for role in FAMILIES:
        member_dir = folder / role
        member_dir.mkdir(exist_ok=False)
        roster[role] = []
        for seed in p[role]:
            t = time.perf_counter()
            row = one(torch, room, train, role, seed, p, member_dir, parent, leg)
            roster[role].append(row)
            count += 1
            emit(
                "trained",
                role=role,
                count=count,
                seed=seed,
                seconds=round(time.perf_counter() - t, 3),
                parity=row["parity"],
                peak_bytes=int(torch.cuda.max_memory_allocated()),
            )
    result = {
        "protocol": data.LOCK,
        "builder": ds.digest(__file__),
        "receipt": receipt_hash,
        "training": sorted(q["months"]),
        "n": len(train),
        "members": roster,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "peak_bytes": int(torch.cuda.max_memory_allocated()),
        "paused": room.paused,
        "promotion": False,
    }
    del train
    torch.cuda.empty_cache()
    return ds.save(folder / "model.json", result)


def load(p, hash_model, receipt_hash):
    folder = data.ROOT / "models"
    f = folder / "model.json"
    check(ds.digest(f) == hash_model, "model manifest changed")
    m = d.d.load_json(f)
    q = data.receipt(p, receipt_hash)
    check(
        m["protocol"] == data.LOCK
        and m["receipt"] == receipt_hash
        and m["builder"] == ds.digest(__file__)
        and m["training"] == sorted(q["months"])
        and max(m["training"]) < min(q["holdout"]),
        "model vintage",
    )
    bundle = {}
    for role in FAMILIES:
        check([r["seed"] for r in m["members"][role]] == p[role], "missing seed")
        bundle[role] = []
        for row in m["members"][role]:
            path = folder / role / f"{row['seed']}.npz"
            check(
                not path.is_symlink()
                and row["file"] == path.name
                and row["parity"] < 1e-4
                and ds.digest(path) == row["sha256"],
                "changed member",
            )
            with np.load(path, allow_pickle=False) as stats:
                bundle[role].append(dict(stats))
    return bundle


def decode(raw, scale):
    check(
        raw.ndim == 3
        and raw.shape[0] > 0
        and raw.shape[1:] == (len(scale), 5)
        and scale.ndim == 1
        and np.isfinite(raw).all()
        and ((scale >= 5) & (scale <= 600)).all(),
        "invalid outputs",
    )
    # Reconstruct the gross forecast in price basis points, not bps of net account return.
    values = raw.astype(np.float64)
    gross = values[:, :, 0].clip(-5, 5) * scale / STRESS_FACTOR
    up, profitable, risk = (1 / (1 + np.exp(-values[:, :, 1:4].clip(-40, 40)))).mean(0).T
    return {"pred": gross.mean(0), "sd": gross.std(0), "up": up, "loss": risk, "stress_win": profitable}


def predict(members, x, scale):
    check(len(members) > 0, "empty enhanced ensemble")
    return decode(np.stack([tr.portable(m, x, scale) for m in members]), scale)
