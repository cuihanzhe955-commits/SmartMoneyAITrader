"""Frozen experiment: separate win odds, payoff and tail heads. No promotion path."""

from __future__ import annotations

import math
import time

import numpy as np

from scripts import spot_flow_archives as a
from scripts import spot_flow_data as data
from scripts import spot_netprofit_train as tr
from scripts import spot_regime_data as rd
from scripts import spot_regime_train as rt
from scripts import spot_shadow_data as ds

ROOT = a.ROOT
check = ds.check
RECEIPT = "1f95e6aeac191a33761a6c02a54ad85674dcce35e589b4a73fae012c72655ba2"
OFFSET = tr.after_cost(0.0, tr.SLIP)
NO_FLOW = np.array(data.FLOW_FIELDS) + data.DIM - len(data.ff.NAMES)


def normalizer(x):
    check(x.ndim == 2 and x.shape[1] == data.DIM and np.isfinite(x).all(), "invalid training features")
    return {
        "center": x.mean(0, dtype=np.float64).astype(np.float32),
        "width": x.std(0, dtype=np.float64).clip(min=1e-8).astype(np.float32),
    }


def transform(x, norm, role):
    check(
        role in ("price", "flow")
        and x.ndim == 2
        and x.shape[1] == data.DIM
        and norm["center"].shape == norm["width"].shape == (data.DIM,)
        and np.all(norm["width"] > 0)
        and np.isfinite(x).all(),
        "bad feature transform",
    )
    z = np.subtract(x, norm["center"], dtype=np.float32)
    z /= norm["width"]
    np.clip(z, -8.0, 8.0, out=z)
    if role == "price":
        z[:, NO_FLOW] = 0.0
    check(np.isfinite(z).all(), "nonfinite transform")
    return z


def labels(rows):
    price = rows["truth"]
    scale = rows["scale"]
    check(np.all((scale >= 5) & (scale <= 600)) and np.isfinite(price).all(), "training labels")
    net = tr.after_cost(price, tr.SLIP)
    return np.column_stack(
        [
            (price / scale).clip(-6, 6),
            net > 0,
            (net / scale).clip(-6, 6),
            rows["drop"],
            price > 0,
            1.0 + 3.0 * rows["old"],
        ]
    ).astype(np.float32)


def loss(torch, out, targets):
    f = torch.nn.functional
    gross, won, net, drop, up, weight = targets.unbind(1)
    loc, prob, win, lose, dip, direction = out.unbind(1)
    robust = f.smooth_l1_loss(loc, gross, reduction="none", beta=1.0)
    value = 0.5 * robust + 0.25 * (loc - gross).square()
    conditional = torch.where(won.bool(), f.softplus(win), -f.softplus(lose))
    payoff = (conditional - net).square()

    def bce(z, y):
        return f.binary_cross_entropy_with_logits(z, y, reduction="none")

    combined = value + 0.3 * payoff + bce(prob, won) + 0.65 * bce(dip, drop) + 0.8 * bce(direction, up)
    return (combined * weight).sum() / weight.sum()


def fit_member(torch, room, seed, X, target, folder, epochs=10):
    room.poll(force=True)
    check(
        X.is_cuda
        and target.is_cuda
        and X.shape == (len(target), data.DIM)
        and target.shape[1] == 6
        and bool(torch.isfinite(target).all())
        and len(X) % 8 == 0,
        "bad GPU batch",
    )
    torch.manual_seed(seed)
    nn = torch.nn
    model = nn.Sequential(
        nn.Linear(data.DIM, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 6)
    ).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01, foreach=False)
    losses = []
    peers = torch.arange(8, device="cuda")
    for _ in range(epochs):
        order = torch.randperm(len(X) // 8, device="cuda")
        total = torch.zeros((), device="cuda")
        for j, blocks in enumerate(order.split(512)):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            idx = (blocks[:, None] * 8 + peers).flatten()
            optim.zero_grad(set_to_none=True)
            y = model(X.index_select(0, idx))
            err = loss(torch, y, target.index_select(0, idx))
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            optim.step()
            total += err.detach() * len(idx)
        value = total.item() / len(X)
        check(math.isfinite(value), "invalid CUDA loss")
        losses.append(value)
    model.eval()
    with torch.inference_mode():
        probe = X[:1024]
        expected = model(probe).cpu().numpy()
    member = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    parity = float(np.abs(rt.forward(member, probe.cpu().numpy()) - expected).max())
    check(parity < 1e-4, "GPU export mismatch")
    path = folder / f"{seed}.npz"
    return {
        "seed": seed,
        "file": path.name,
        "sha256": rd.store(path, **member),
        "curve": losses,
        "parity": parity,
    }


def decode(raw, scale):
    check(
        raw.ndim == 3
        and len(raw) > 0
        and raw.shape[1:] == (len(scale), 6)
        and np.all((scale >= 5) & (scale <= 600))
        and np.isfinite(raw).all(),
        "invalid outputs",
    )
    loc, win_logit, positive, negative, dip, direction = raw.astype(np.float64).transpose(2, 0, 1)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x.clip(-45, 45)))

    prob = sigmoid(win_logit)
    direct = tr.after_cost(loc.clip(-6, 6) * scale, tr.SLIP)
    payoff = scale * (
        prob * np.logaddexp(0.0, positive).clip(0, 6) - (1 - prob) * np.logaddexp(0.0, negative).clip(0, 6)
    )
    gross = (0.5 * (direct + payoff) - OFFSET) / tr.FACTOR
    return {
        "pred": gross.mean(0),
        "sd": gross.std(0),
        "up": sigmoid(direction).mean(0),
        "loss": sigmoid(dip).mean(0),
        "win": prob.mean(0),
    }


def forecast(members, x, scale, norm, role):
    standardized = transform(x, norm, role)
    return decode(np.stack([rt.forward(w, standardized) for w in members]), scale)


def correction(raw, rows):
    """Give each distinct UTC 4h block equal weight, even during broad selloffs."""
    mask = rows["old"]
    check(mask.dtype == bool and mask.any() and len(raw) == len(mask), "no calibration candidates")
    blocks, inverse = np.unique(rows["stamp"][mask] // (4 * data.HOUR), return_inverse=True)
    err = (rows["truth"] - raw)[mask]
    residual = np.bincount(inverse, weights=err) / np.bincount(inverse)
    adjust = float(np.clip(residual.sum() / (len(blocks) + 128), -30, 30))
    check(math.isfinite(adjust), "nonfinite correction")
    return {"blocks": len(blocks), "rows": int(mask.sum()), "bias_bp": adjust}


def decide(old, raw, bias):
    check(
        old.dtype == bool
        and abs(bias) <= 30
        and all(v.shape == old.shape and np.isfinite(v).all() for v in raw.values())
        and np.all(raw["sd"] >= 0)
        and all(((raw[k] >= 0) & (raw[k] <= 1)).all() for k in ("up", "loss", "win")),
        "bad decision fields",
    )
    pred = raw["pred"] + bias
    net = tr.after_cost(pred, tr.SLIP)
    stress = tr.after_cost(pred, 2 * tr.SLIP)
    cushion = 12.5 * raw["loss"]
    flag = old & (raw["win"] > 0.5) & (stress > cushion)
    check(not np.any(flag & ((net <= 0) | (stress <= 0) | ~old)), "cost bypass")
    return {**raw, "pred": pred, "net": net, "stress": stress, "buffer": cushion, "flag": flag}


def train(p, torch, room, emit):
    start = time.perf_counter()
    fit = data.arrays(p, "fit", RECEIPT)
    cal = data.arrays(p, "calibration", RECEIPT)
    check(
        max(fit["stamp"]) + 241 * data.MINUTE < min(cal["stamp"])
        and max(cal["stamp"]) + 241 * data.MINUTE < min(rd.start(m) for m in p["secondary"] + p["primary"]),
        "overlapping labels",
    )
    check(len(fit["X"]) == 590856 and len(cal["X"]) == 4224 and len(p["seeds"]) == 12, "sample count")
    norm = normalizer(fit["X"])
    folder = ROOT / "models"
    check(not folder.is_symlink() and not any(folder.iterdir()), "target not empty")
    norm_hash = rd.store(folder / "norm.npz", **norm)
    target = torch.as_tensor(labels(fit), device="cuda")
    records = {}
    biases = {}
    count = 0
    for role in p["roles"]:
        out = folder / role
        out.mkdir(exist_ok=False)
        room.poll(force=True)
        x = torch.as_tensor(transform(fit["X"], norm, role), device="cuda")
        records[role] = []
        for seed in p["seeds"]:
            begin = time.perf_counter()
            member = fit_member(torch, room, seed, x, target, out)
            count += 1
            records[role].append(member)
            emit(
                "trained",
                role=role,
                count=count,
                seed=seed,
                seconds=round(time.perf_counter() - begin, 3),
                parity=member["parity"],
                peak_bytes=int(torch.cuda.max_memory_allocated()),
            )
        del x
        torch.cuda.empty_cache()
        ensemble = rt.load_role(out, records[role], p["seeds"])
        raw = forecast(ensemble, cal["X"], cal["scale"], norm, role)
        biases[role] = correction(raw["pred"], cal)
        emit("calibrated", role=role, **biases[role])
    check(count == 24, "incomplete run")
    return ds.save(
        folder / "model.json",
        {
            "receipt": RECEIPT,
            "source": ds.digest(__file__),
            "protocol": a.LOCK,
            "norm": norm_hash,
            "members": records,
            "bias": biases,
            "scored": False,
            "live": False,
            "promotion": False,
            "train_rows": len(fit["X"]),
            "calibration_rows": len(cal["X"]),
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "peak_bytes": int(torch.cuda.max_memory_allocated()),
            "pause_seconds": room.paused,
            "seconds": round(time.perf_counter() - start, 3),
        },
    )


def load(p, digest):
    folder = ROOT / "models"
    file = folder / "model.json"
    check(ds.digest(file) == digest, "changed weights manifest")
    spec = a.read(file)
    check(
        spec["source"] == ds.digest(__file__)
        and spec["protocol"] == a.LOCK
        and spec["receipt"] == RECEIPT
        and ds.digest(folder / "norm.npz") == spec["norm"],
        "model mismatch",
    )
    with np.load(folder / "norm.npz", allow_pickle=False) as f:
        norm = dict(f)
    nets = {role: rt.load_role(folder / role, spec["members"][role], p["seeds"]) for role in p["roles"]}
    return norm, nets, spec["bias"]
