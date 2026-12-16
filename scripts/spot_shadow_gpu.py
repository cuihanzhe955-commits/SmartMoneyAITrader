"""Train a larger, price-only challenger and a time-correct historical TCN on CUDA. No orders."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_gpu_data as data, spot_shadow_train as old

ROOT = data.ROOT
SHAPE = (64, 96, 48, 5)


def network(torch):
    nn = torch.nn
    return nn.Sequential(nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 5))


def forward(state, x):
    ds.check(x.ndim == 2 and x.shape[1] == 64 and np.isfinite(x).all(), "bad 64-channel input")
    h = x
    for k in ("0", "2", "4"):
        h = h @ state[k + ".weight"].T + state[k + ".bias"]
        if k != "4":
            h = h / (1 + np.exp(-h.clip(-60, 60)))
    ds.check(h.shape == (len(x), 5) and np.isfinite(h).all(), "invalid output")
    return h


def ensemble(members, x, scale):
    ds.check(
        len(members) > 0
        and scale.shape == (len(x),)
        and np.isfinite(scale).all()
        and np.all((scale >= 5) & (scale <= 120)),
        "untrusted scale",
    )
    results = []
    for i in range(0, len(x), 4096):
        vals = []
        for net in members:
            h = forward(net, x[i : i + 4096])
            p = old.outputs(h, scale[i : i + 4096])
            vals.append(np.column_stack([p, 1 / (1 + np.exp(-h[:, 4].clip(-30, 30)))]))
        v = np.stack(vals, axis=0).astype(np.float64)
        results.append(np.column_stack([v.mean(axis=0), v[:, :, 0].std(axis=0)]))
    return np.concatenate(results)


def tcn_predict(members, bars, assets, minutes):
    """Given end index t, the 16 feature rows end on t, with BTC lagged one full bar."""
    ds.check(len(minutes) % len(assets) == 0 and np.isfinite(bars).all(), "bad TCN panel")
    grid = minutes.reshape(-1, len(assets))
    t = grid[:, 0]
    ds.check((grid == t[:, None]).all() and t.min() >= 17 and t.max() < len(bars), "TCN input time")
    predicted = []
    for i in range(len(assets)):
        v = ds.features(bars[:, i], bars[:, assets.index("BTCUSDT")])
        x = v[t[:, None] + np.arange(-17, -1)]
        predicted.append(
            np.concatenate([old.predict(members, x[j : j + 1024])[0][:, 0] for j in range(0, len(x), 1024)])
        )
    return np.stack(predicted, axis=1).ravel()


def load_fold(p):
    folder = ROOT / "train_input"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    ds.check(
        receipt["protocol"] == data.PROTOCOL
        and receipt["builder"] == ds.digest(data.__file__)
        and set(receipt["months"]) == set(p["train"] + p["validation"]),
        "unregistered feature matrix",
    )
    for name, row in receipt["months"].items():
        ds.check(ds.digest(folder / (name + ".npy")) == row["sha256"], "changed input fold")
    return folder, receipt


def dataset(torch, folder, receipt, months, room):
    sizes = [receipt["months"][m]["n"] for m in months]
    result = torch.empty((sum(sizes), 67), dtype=torch.float32, device="cuda")
    offset = 0
    for m, n in zip(months, sizes, strict=True):
        room.poll()
        matrix = np.load(folder / (m + ".npy"), allow_pickle=False)
        ds.check(
            matrix.shape == (n, 67) and matrix.dtype == np.float32 and np.isfinite(matrix).all(),
            "malformed feature matrix",
        )
        result[offset : offset + n].copy_(torch.from_numpy(matrix))
        offset += n
        del matrix
    return result


def loss_fn(torch, pred, batch):
    f = torch.nn.functional
    target = batch[:, 65]
    z = (target / batch[:, 64]).clamp(-5, 5)
    magnitude = f.smooth_l1_loss(pred[:, 0], z) + 0.1 * f.mse_loss(pred[:, 0], z)
    up = f.binary_cross_entropy_with_logits(pred[:, 1], (target.sign() + 1) / 2)
    negative = f.smooth_l1_loss(f.softplus(pred[:, 2]), (-z).relu())
    large = f.binary_cross_entropy_with_logits(pred[:, 3], (target > 50).float())
    adverse = f.binary_cross_entropy_with_logits(pred[:, 4], batch[:, 66])
    return magnitude + 0.60 * up + 0.35 * negative + 0.15 * large + 0.25 * adverse


def train_member(torch, model, train, p, room):
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=0.01, foreach=False)
    curve = []
    n = len(train)
    for _ in range(p["epochs"]):
        perm = torch.randperm(n, device="cuda")
        epoch = torch.zeros((), device="cuda")
        for j, index in enumerate(perm.split(p["batch"])):
            if j % 24 == 0:
                torch.cuda.synchronize()
                room.poll()
                time.sleep(0.004)
            batch = torch.index_select(train, 0, index)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(torch, model(batch[:, :64]), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            epoch += loss.detach() * len(batch)
        score = epoch.item() / n
        ds.check(math.isfinite(score), "non-finite training objective")
        curve.append(score)
    return curve


def dump(torch, folder, seed, model, curve, sample, legacy):
    model.eval()
    member = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    with torch.inference_mode():
        actual = model(torch.from_numpy(sample).to("cuda")).cpu().numpy()
    expected = old.numpy_forward(member, sample) if legacy else forward(member, sample)
    gap = float(np.abs(actual - expected).max())
    ds.check(gap < 0.0001, "CUDA export mismatch")
    filename = ("tcn-" if legacy else "gpu-") + str(seed) + ".npz"
    with (folder / filename).open("xb") as fd:
        np.savez(fd, **member)
    receipt = dict(
        file=filename,
        seed=seed,
        sha256=ds.digest(folder / filename),
        curve=curve,
        parity_gap=gap,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    print("trained", filename, "loss", curve[-1], "parity", gap, flush=True)
    return member, receipt


def historic_control(torch, room, folder):
    # Never load the 2026 adapted member weights into a 2025 out-of-sample comparison.
    stage = ds.ROOT / "stage-reviewed"
    spec = ds.plan()
    meta = json.loads((stage / "receipt.json").read_bytes())
    ds.check(
        meta["source"] == ds.digest(ds.__file__) and meta["plan"] == ds.digest(ds.ROOT / "plan.json"),
        "incorrect original experiment",
    )
    for m in spec["training_months"]:
        name = m + ".npy"
        ds.check(ds.digest(stage / name) == meta["files"][name], "historical control prices")
    xy = old.month_tensors(torch, stage, spec["training_months"])
    sample = xy[0][xy[1][:256, None] + torch.arange(-15, 1, device="cuda"), :8].cpu().numpy()
    members, info = [], []
    for seed in spec["model"]["seeds"]:
        room.poll(force=True)
        torch.manual_seed(seed)
        net = old.network(torch, spec["model"]["channels"]).to("cuda")
        trace = old.fit(torch, net, xy, spec["model"]["pre_epochs"], 0.002, room, True)
        member, rec = dump(torch, folder, seed, net, trace, sample, True)
        members.append(member)
        info.append(rec)
        del net
    return members, info, len(xy[1])


def freeze_training(out):
    from scripts.weekly_learning_model import gpu_room

    p = data.plan()
    folder, receipt = load_fold(p)
    started = ds.ms()
    capacity = old.Capacity(gpu_room)
    capacity.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    ds.check(torch.cuda.is_available(), "CUDA unavailable, training deferred")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.22)
    out.mkdir(exist_ok=False)
    print("CUDA", torch.cuda.get_device_name(0), len(p["train"]), "training months", flush=True)
    control, old_meta, n = historic_control(torch, capacity, out)
    gc.collect()
    torch.cuda.empty_cache()
    capacity.poll(force=True)
    independent = data.prices(p["validation"][0], p)
    cal = data.panel(independent, p["assets"], step=5)
    ref = tcn_predict(control, independent, p["assets"], cal["minute"])
    ref_scale, ref_grid = old.choose_scale(ref, cal["target"])
    train = dataset(torch, folder, receipt, p["train"], capacity)
    members = []
    records = []
    print("new model", len(train), "training windows", len(cal["target"]), "calibration windows", flush=True)
    for seed in p["seeds"]:
        capacity.poll(force=True)
        torch.manual_seed(seed)
        model = network(torch).to("cuda")
        curve = train_member(torch, model, train, p, capacity)
        member, rec = dump(torch, out, seed, model, curve, cal["x"][:512], False)
        members.append(member)
        records.append(rec)
        del model
    scored = ensemble(members, cal["x"], cal["scale"])
    scale, grid = old.choose_scale(scored[:, 0], cal["target"])
    report = dict(
        protocol=data.PROTOCOL,
        features=receipt["builder"],
        trainer=ds.digest(__file__),
        old_code=ds.digest(old.__file__),
        input_lock=ds.digest(folder / "receipt.json"),
        started=started,
        finished=ds.ms(),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        paused=capacity.paused,
        telemetry=len(capacity.snapshots),
        historical=dict(n=n, members=old_meta, scale=ref_scale, grid=ref_grid),
        candidate=dict(n=len(train), members=records, scale=scale, grid=grid),
        validation=dict(
            n=len(cal["target"]), down_by_coin=cal["drop"].reshape(-1, len(p["assets"])).mean(axis=0).tolist()
        ),
    )
    print("model", ds.save(out / "model.json", report), flush=True)


def load(out):
    p = data.plan()
    m = json.loads((out / "model.json").read_bytes())
    ds.check(
        m["protocol"] == data.PROTOCOL
        and m["trainer"] == ds.digest(__file__)
        and m["features"] == ds.digest(data.__file__)
        and m["old_code"] == ds.digest(old.__file__)
        and m["input_lock"] == ds.digest(ROOT / "train_input/receipt.json"),
        "changed training method",
    )
    results = {}
    for tag, seeds, prefix in [
        ("candidate", p["seeds"], "gpu"),
        ("historical", ds.plan()["model"]["seeds"], "tcn"),
    ]:
        group = m[tag]["members"]
        ds.check([r["seed"] for r in group] == seeds and m[tag]["scale"] in old.SCALES, "changed ensemble")
        result = []
        for rec in group:
            ds.check(rec["file"] == f"{prefix}-{rec['seed']}.npz", "unknown model path")
            file = out / rec["file"]
            ds.check(ds.digest(file) == rec["sha256"], "changed model bytes")
            with np.load(file, allow_pickle=False) as pack:
                result.append(dict(pack))
        results[tag] = result
    return m, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True)
    arg = parser.parse_args()
    ds.check(arg.dest.isascii() and arg.dest.isalnum() and len(arg.dest) < 30, "unsafe training name")
    freeze_training(ROOT / arg.dest)
