"""Second-stage quality ranking fitted only on out-of-time, eligible old-model signals."""

from __future__ import annotations

import math
import time

import numpy as np

from scripts import spot_filter_data as data
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds

check = ds.check


def split(minute, month):
    check(month in ("2024-05", "2024-06"), "not a fit month")
    check(minute.ndim == 1 and np.issubdtype(minute.dtype, np.integer) and (minute >= 0).all(), "bad time")
    if month == "2024-05":
        return np.ones_like(minute, dtype=bool), np.zeros_like(minute, dtype=bool)
    start = 15 * 1440
    return minute + 241 < start, minute >= start


def features(x, scale, pred):
    # Never feed a realized label, buy policy or future path into the ranker.
    old, net = pred["old"], pred["net"]
    check(
        scale.shape == (len(x),) and x.shape == (len(x), 64) and ((scale >= 5) & (scale <= 600)).all(),
        "shape or scale",
    )
    values = np.column_stack(
        [
            x,
            np.log(scale),
            old["pred"] / scale,
            old["sd"] / scale,
            old["up"],
            old["loss"],
            net["net"] / scale,
            net["net_sd"] / scale,
            net["up"],
            net["loss"],
            net["prob_beats_cost"],
        ]
    )
    check(values.shape == (len(x), 74) and np.isfinite(values).all(), "unsafe input")
    return values


def weights(groups, won):
    # Overlapping 5-minute labels are not independent. Give each active 4h UTC block equal mass.
    check(groups.shape == won.shape and len(won) > 0 and won.dtype == bool, "rows")
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    mass = 1.0 / counts[index]
    mass /= mass.mean()
    p = np.average(won, weights=mass)
    check(0 < p < 1, "single class")
    balance = np.where(won, 0.5 / p, 0.5 / (1 - p))
    return mass, balance


def labels(y, drop, groups):
    base = tr.after_cost(y, tr.SLIP)
    stress = tr.after_cost(y, 2 * tr.SLIP)
    won = base > 0
    mass, balance = weights(groups, won)
    arr = np.column_stack([((0.75 * base + 0.25 * stress) / 150).clip(-4, 4), won, drop, mass, balance])
    check(np.isfinite(arr).all(), "label")
    return arr.astype(np.float32)


def rows(p, manifest, bundle, emit):
    fit, cal = [], []
    times = {}
    for month in p["fit"]:
        table = data.prices(p, manifest, month, "fit")
        panel = d.hd.panel(table, p["assets"], True)
        values = panel["x"]
        scale = panel["scale"]
        # Bound the resident memory of the two immutable first-stage ensembles.
        for j in range(0, len(values), 4096):
            d.yield_for_desk()
            sl = slice(j, j + 4096)
            pred = ev.predict(bundle, values[sl], scale[sl])
            x = features(values[sl], scale[sl], pred)
            minute = panel["minute"][sl]
            group = int(month[-2:]) * 10000 + (minute + 1) // 240
            a, b = split(minute, month)
            pick = pred["old"]["flag"]
            a, b = a & pick, b & pick
            if a.any():
                fit.append((x[a], panel["target"][sl][a], panel["drop"][sl][a], group[a]))
            if b.any():
                # Calibration carries no return, risk or outcome information to the optimizer.
                cal.append((x[b], group[b]))
        times[month] = len(table)
        emit("fit_panel", month=month, minutes=len(table), samples=len(values))
    check(fit and cal, "no opportunities in fit or calibration")
    x, y, drop, g = (np.concatenate(col) for col in zip(*fit, strict=True))
    cx, cg = (np.concatenate(col) for col in zip(*cal, strict=True))
    record = {
        "minutes": times,
        "train": len(x),
        "train_blocks": len(np.unique(g)),
        "calibration": len(cx),
        "calibration_blocks": len(np.unique(cg)),
    }
    emit("support", **record)
    check(
        len(x) >= 128
        and record["train_blocks"] >= 16
        and len(cx) >= 64
        and record["calibration_blocks"] >= 8,
        "insufficient independent block support",
    )
    check(np.intersect1d(g, cg).size == 0, "block leaked")
    return x, labels(y, drop, g), cx, record


def standard(x, mu, scale):
    check(
        mu.shape == scale.shape == (74,)
        and x.ndim == 2
        and x.shape[1] == 74
        and np.isfinite(x).all()
        and np.isfinite(mu).all()
        and np.isfinite(scale).all()
        and (scale > 0).all(),
        "normalization",
    )
    return np.clip((x - mu) / scale, -6, 6).astype(np.float32)


def forward(member, x):
    for idx in (0, 2, 4):
        x = x @ member[f"{idx}.weight"].T + member[f"{idx}.bias"]
        if idx != 4:
            x = x / (1 + np.exp(-x.clip(-60, 60)))
    check(x.shape == (len(x), 3) and np.isfinite(x).all(), "portable inference")
    return x


def quality(raw):
    check(raw.ndim == 2 and raw.shape[1] == 3 and np.isfinite(raw).all(), "outputs")
    earn, win, drop = raw.astype(np.float64).T
    return (
        earn
        + 0.5 * (1 / (1 + np.exp(-win.clip(-40, 40))) - 0.5)
        - 0.35 * (1 / (1 + np.exp(-drop.clip(-40, 40))) - 0.5)
    )


def scores(members, x):
    check(bool(members), "empty ensemble")
    return np.mean(np.stack([quality(forward(m, x)) for m in members]), axis=0)


def objective(torch, raw, target):
    f = torch.nn.functional
    earn, win, drop, weight, balance = target.unbind(1)
    error = f.smooth_l1_loss(raw[:, 0], earn, reduction="none")
    payoff = f.binary_cross_entropy_with_logits(raw[:, 1], win, reduction="none")
    risk = f.binary_cross_entropy_with_logits(raw[:, 2], drop, reduction="none")
    return (weight * (0.55 * error + 0.30 * balance * payoff + 0.15 * risk)).mean()


def train_one(torch, room, p, seed, x, y, probe):
    check(x.is_cuda and y.is_cuda and probe.is_cuda, "NVIDIA CUDA required")
    room.poll(force=True)
    torch.manual_seed(seed)
    nn = torch.nn
    a, b, c, h = p["architecture"]
    net = nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c), nn.SiLU(), nn.Linear(c, h)).to("cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"], foreach=False)
    curve = []
    for _ in range(p["epochs"]):
        total = torch.zeros((), device="cuda")
        order = torch.randperm(len(x), device=x.device)
        for j, ix in enumerate(order.split(p["batch"])):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            opt.zero_grad(set_to_none=True)
            loss = objective(torch, net(x.index_select(0, ix)), y.index_select(0, ix))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
            opt.step()
            total += len(ix) * loss.detach()
        metric = total.item() / len(x)
        check(math.isfinite(metric), "non-finite training")
        curve.append(metric)
    net.eval()
    with torch.inference_mode():
        output = net(probe).cpu().numpy()
    state = {key: v.detach().cpu().numpy() for key, v in net.state_dict().items()}
    delta = float(np.max(np.abs(forward(state, probe.cpu().numpy()) - output)))
    check(delta < 1e-4, "CPU export differs from CUDA")
    return state, curve, delta


MANIFEST = "45829b00c9c340fc5496b84800876a11066b06e635610c22ab1eecbfb5eb9ba2"


def build():
    p = data.plan()
    bundle = ev.controls(d.plan(), p["models"], "primary")

    def emit(kind, **payload):
        print(kind, payload, flush=True)

    x, y, cx, support = rows(p, MANIFEST, bundle, emit)
    file = data.ROOT / "candidates.npz"
    with file.open("xb") as f:
        np.savez(f, fit=x, labels=y, cal=cx)
    receipt = {
        "protocol": data.LOCK,
        "inventory": MANIFEST,
        "data": ds.digest(file),
        "support": support,
        "source": ds.digest(__file__),
        "loader": ds.digest(data.__file__),
    }
    print("fit receipt", ds.save(data.ROOT / "candidates.json", receipt), flush=True)


def fit(torch, room, p, receipt_hash, folder, emit):
    file = data.ROOT / "candidates.json"
    check(ds.digest(file) == receipt_hash, "changed training receipt")
    info = d.d.load_json(file)
    src = data.ROOT / "candidates.npz"
    check(
        info["protocol"] == data.LOCK
        and info["inventory"] == MANIFEST
        and info["data"] == ds.digest(src)
        and info["source"] == ds.digest(__file__)
        and info["loader"] == ds.digest(data.__file__),
        "lineage mismatch",
    )
    with np.load(src, allow_pickle=False) as f:
        x, y, cx = f["fit"], f["labels"], f["cal"]
    check(
        x.shape == (info["support"]["train"], 74)
        and y.shape == (len(x), 5)
        and cx.shape == (info["support"]["calibration"], 74)
        and np.isfinite(y).all(),
        "training shapes",
    )
    mu = x.mean(0)
    std = np.maximum(x.std(0), 1e-5)
    tx = torch.as_tensor(standard(x, mu, std), device="cuda")
    ty = torch.as_tensor(y, device="cuda")
    sample = standard(cx, mu, std)
    probe = torch.as_tensor(sample[:512], device="cuda")
    check(not folder.is_symlink() and not any(folder.iterdir()), "model directory not empty")
    records = []
    members = []
    for seed in p["seeds"]:
        t = time.perf_counter()
        state, curve, delta = train_one(torch, room, p, seed, tx, ty, probe)
        target = folder / f"{seed}.npz"
        with target.open("xb") as f:
            np.savez(f, **state)
        members.append(state)
        records.append({"seed": seed, "sha256": ds.digest(target), "loss": curve, "max_export_error": delta})
        emit(
            "trained",
            seed=seed,
            count=len(records),
            seconds=round(time.perf_counter() - t, 3),
            parity=delta,
            peak_bytes=int(torch.cuda.max_memory_allocated()),
        )
    cal = scores(members, sample)
    cutoff = float(np.quantile(cal, 0.25, method="linear"))
    check(math.isfinite(cutoff) and np.ptp(cal) > 1e-7, "degenerate calibration")
    model = {
        "protocol": data.LOCK,
        "source": ds.digest(__file__),
        "receipt": receipt_hash,
        "inputs": info,
        "members": records,
        "mean": mu.tolist(),
        "std": std.tolist(),
        "cutoff": cutoff,
        "share_kept_calibration": float((cal >= cutoff).mean()),
        "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(0),
        "automatic_promotion": False,
    }
    del tx, ty, probe
    torch.cuda.empty_cache()
    return ds.save(folder / "model.json", model)


def load(p, folder, model_hash):
    path = folder / "model.json"
    check(ds.digest(path) == model_hash, "model changed")
    spec = d.d.load_json(path)
    check(
        spec["source"] == ds.digest(__file__)
        and spec["protocol"] == data.LOCK
        and [m["seed"] for m in spec["members"]] == p["seeds"],
        "wrong ensemble",
    )
    members = []
    for m in spec["members"]:
        path = folder / f"{m['seed']}.npz"
        check(not path.is_symlink() and ds.digest(path) == m["sha256"], "weight digest")
        with np.load(path, allow_pickle=False) as fp:
            members.append(dict(fp))
    return members, np.array(spec["mean"]), np.array(spec["std"]), spec["cutoff"]


if __name__ == "__main__":
    build()
