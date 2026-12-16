"""Causal hourly pretraining, unchanged reference fits, and a regime-conditioned spot forecaster."""

from __future__ import annotations

import math
import time

import numpy as np

from scripts import spot_consensus_train as prior
from scripts import spot_netprofit_data as d
from scripts import spot_regime_archives as archives
from scripts import spot_regime_cal as calibration
from scripts import spot_regime_data as data
from scripts import spot_shadow_data as ds

check = ds.check
ROOT = archives.ROOT
ROLES = ("macro", "legacy", "previous", "enhanced", "regime")


def forward(weights, x):
    a = x.astype(np.float32, copy=False)
    for layer in ("0", "2", "4"):
        a = a @ weights[layer + ".weight"].T + weights[layer + ".bias"]
        if layer != "4":
            a = a / (1 + np.exp(-a.clip(-60, 60)))
    check(np.isfinite(a).all(), "invalid portable output")
    return a


def macro_outputs(members, x):
    check(
        x.ndim == 2 and x.shape[1] == 48 and len(members) > 0 and np.isfinite(x).all(), "invalid market input"
    )
    y = np.stack([forward(m, x) for m in members]).astype(np.float64)
    logits = y[:, :, 1:]
    values = np.exp(logits - logits.max(2, keepdims=True))
    probs = (values / values.sum(2, keepdims=True)).mean(0)
    check(np.allclose(probs.sum(1), 1, atol=1e-6), "market probabilities")
    return np.column_stack([y[:, :, 0].clip(-5, 5).mean(0), probs]).astype(np.float32)


def augments(hours, members):
    x = hours["x"]
    state = hours["state"]
    check(np.isin(state, [-1, 0, 1]).all() and len(state) == len(x), "regimes")
    z = np.column_stack([x, np.eye(3, dtype=np.float32)[state + 1], macro_outputs(members, x)])
    # Unknown history is masked and cannot be substituted for sideways.
    z[~hours["valid"]] = np.nan
    return z


def pack(x, scale, context):
    check(
        x.shape == (len(scale), 64)
        and context.shape == (len(x) // 8, 55)
        and len(scale) % 8 == 0
        and np.isfinite(context).all()
        and np.isfinite(x).all()
        and ((scale >= 5) & (scale <= 600)).all(),
        "bad causal rows",
    )
    return np.column_stack([x, np.log1p(scale) / 5, context.repeat(8, axis=0)]).astype(np.float32)


def forecast(members, x, scale, context):
    check(len(members) > 0, "no members")
    values = pack(x, scale, context)
    # Bound CPU-side calibration allocations without changing group membership.
    parts = []
    for i in range(0, len(x), 4096):
        sl = slice(i, i + 4096)
        parts.append(prior.decode(np.stack([forward(w, values[sl]) for w in members]), scale[sl]))
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def loss(torch, role, y, target):
    f = torch.nn.functional
    if role == "macro":
        classes = (target > 50).long() + (target >= -50).long()
        return f.smooth_l1_loss(y[:, 0], (target / 150).clamp(-5, 5)) + 0.5 * f.cross_entropy(
            y[:, 1:], classes
        )
    check(role == "regime", "objective")
    over = (y[:, 0] - target[:, 0]).relu()
    return prior.objective(torch, y, target) + 0.12 * f.smooth_l1_loss(over, torch.zeros_like(over))


def train_member(torch, room, role, seed, x, target, cfg, folder):
    check(
        role in ("macro", "regime") and x.is_cuda and target.is_cuda and len(x) == len(target), "GPU inputs"
    )
    room.poll(force=True)
    torch.manual_seed(seed)
    nn = torch.nn
    a, b, c, k = (48, 96, 48, 4) if role == "macro" else (120, 160, 80, 5)
    check(x.shape[1] == a and bool(torch.isfinite(x).all()) and bool(torch.isfinite(target).all()), "shape")
    model = nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c), nn.SiLU(), nn.Linear(c, k)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False)
    history = []
    width = 1 if role == "macro" else 8
    check(len(x) % width == 0 and cfg["batch"] % width == 0, "broken group")
    peers = torch.arange(width, device="cuda")
    for _ in range(cfg["epochs"]):
        order = torch.randperm(len(x) // width, device="cuda")
        total = torch.zeros((), device=x.device)
        for j, blocks in enumerate(order.split(cfg["batch"] // width)):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            indices = (blocks[:, None] * width + peers).flatten()
            opt.zero_grad(set_to_none=True)
            out = model(x.index_select(0, indices))
            error = loss(torch, role, out, target.index_select(0, indices))
            error.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            opt.step()
            total += error.detach() * len(indices)
        value = total.item() / len(x)
        check(math.isfinite(value), "nonfinite training")
        history.append(value)
    model.eval()
    probe = x[:640]
    with torch.inference_mode():
        pred = model(probe).cpu().numpy()
    member = {key: val.detach().cpu().numpy() for key, val in model.state_dict().items()}
    delta = float(np.abs(forward(member, probe.cpu().numpy()) - pred).max())
    check(delta < 1e-4, "CUDA/export mismatch")
    path = folder / f"{seed}.npz"
    digest = data.store(path, **member)
    return {"seed": seed, "file": path.name, "sha256": digest, "parity": delta, "curve": history}


def load_role(folder, records, seeds):
    check([r["seed"] for r in records] == seeds, "missing member")
    layers = []
    for row in records:
        path = folder / f"{row['seed']}.npz"
        check(
            path.name == row["file"]
            and not path.is_symlink()
            and ds.digest(path) == row["sha256"]
            and row["parity"] < 0.0001,
            "bad member",
        )
        with np.load(path, allow_pickle=False) as f:
            layers.append(dict(f))
    return layers


def train_all(p, torch, room, receipt, emit):
    q = data.receipt(p, receipt)
    folder = ROOT / "models"
    check(not folder.is_symlink() and not any(folder.iterdir()), "weights exist")
    with np.load(ROOT / "inputs/macro.npz", allow_pickle=False) as source:
        market = dict(source)
    idx = market["train"]
    check(
        (idx + 5 < (data.start(p["fit"][0]) - data.start(p["hours"][0])) // data.HOUR).all(),
        "macro time leak",
    )
    context = None
    rows = None
    refs = {}
    saved = {}
    models = {}
    count = 0
    for role in ROLES:
        destination = folder / role
        destination.mkdir(exist_ok=False)
        if role == "macro":
            x = torch.as_tensor(market["x"][idx], device="cuda")
            target = torch.as_tensor(market["gross"], dtype=torch.float32, device="cuda")
        elif role == "legacy":
            context = augments(market, models["macro"])
            rows, _, slots = data.arrays(p, q, "fit")
            check(market["valid"][slots].all(), "gap in market history")
            matrix = torch.as_tensor(rows, device="cuda")
            refs = {"legacy": d.hd.plan(), "previous": d.plan()}
        elif role == "regime":
            x = torch.as_tensor(pack(rows[:, :64], rows[:, 64], context[slots]), device="cuda")
            target = prior.labels(torch, matrix)
        saved[role] = []
        for seed in p[role]:
            begin = time.perf_counter()
            if role in ("macro", "regime"):
                row = train_member(
                    torch,
                    room,
                    role,
                    seed,
                    x,
                    target,
                    p["macro_cfg" if role == "macro" else "optimizer"],
                    destination,
                )
            else:
                row = prior.one(
                    torch, room, matrix, role, seed, p, destination, refs["previous"], refs["legacy"]
                )
            saved[role].append(row)
            count += 1
            emit(
                "trained",
                count=count,
                role=role,
                seed=seed,
                seconds=round(time.perf_counter() - begin, 3),
                parity=row["parity"],
                peak_bytes=int(torch.cuda.max_memory_allocated()),
            )
        models[role] = load_role(destination, saved[role], p[role])
        if role in ("macro", "regime"):
            del x, target
        if role == "regime":
            del matrix
        torch.cuda.empty_cache()
    check(count == 45, "incomplete ensemble")
    emit("calibration_only", months=p["calibration"])
    rows_c, stamps_c, slots_c = data.arrays(p, q, "calibration")
    check(market["valid"][slots_c].all(), "invalid calibration")
    raw = forecast(models["regime"], rows_c[:, :64], rows_c[:, 64], context[slots_c])
    coeff = calibration.fit(
        raw["pred"], rows_c[:, 65], rows_c[:, 64], market["state"][slots_c].repeat(8), stamps_c.repeat(8)
    )
    meta = {
        "protocol": archives.LOCK,
        "source": ds.digest(__file__),
        "receipt": receipt,
        "members": saved,
        "coeff": coeff,
        "training": p["fit"],
        "rows": len(rows),
        "calibration": p["calibration"],
        "calibration_rows": len(rows_c),
        "pretrain_hours": len(idx),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "peak_bytes": int(torch.cuda.max_memory_allocated()),
        "paused": room.paused,
        "promotion": False,
    }
    return ds.save(folder / "model.json", meta)


def load(p, digest, receipt):
    f = ROOT / "models/model.json"
    check(ds.digest(f) == digest, "weights changed")
    spec = d.d.load_json(f)
    check(
        spec["protocol"] == archives.LOCK
        and spec["source"] == ds.digest(__file__)
        and spec["receipt"] == receipt
        and spec["training"] == p["fit"]
        and spec["calibration"] == p["calibration"],
        "model vintage",
    )
    return {role: load_role(f.parent / role, spec["members"][role], p[role]) for role in ROLES}, spec["coeff"]
