"""Portable AdamW blocks with numeric two-vault checkpoints and measured GPU admission."""

import math
import os
import time

import numpy as np

from scripts import spot_model_checkpoint as cp
from scripts import spot_paced_gpu as capacity
from scripts import spot_patch_model as patch
from scripts import spot_spread_model as model
from scripts.spot_model_store import digest
from scripts.spot_model_store import require as check


def prepare():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 2) // 3)))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.15)
    return torch


def choose_device(torch):
    raw = capacity.sample()
    mode = capacity.decide(raw)
    if mode == "wait" or not torch.cuda.is_available():
        return "cpu"
    if mode == "paced":
        time.sleep(0.35)
    return "cuda"


def adam(torch, net, lr):
    return torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=0.01, foreach=False, fused=False
    )


def weights(net):
    return {k: x.detach().cpu().numpy().copy() for k, x in net.state_dict().items()}


def restore(torch, net, values):
    net.load_state_dict({k: torch.as_tensor(x) for k, x in values.items()}, strict=True)


def tensors(net, opt):
    out = {"model." + k: x for k, x in weights(net).items()}
    for i, par in enumerate(net.parameters()):
        current = opt.state[par]
        check(set(current) == {"step", "exp_avg", "exp_avg_sq"}, "AdamW state fields")
        for k, v in current.items():
            out[f"adam.{i}.{k}"] = v.detach().cpu().numpy().copy()
    return out


def load_state(torch, net, opt, arrays, step):
    vals = {k[6:]: v for k, v in arrays.items() if k.startswith("model.")}
    check(
        len(arrays) == len(vals) + 3 * len(list(net.parameters())), "checkpoint layout"
    )
    restore(torch, net, vals)
    for i, par in enumerate(net.parameters()):
        for k in ("step", "exp_avg", "exp_avg_sq"):
            x = torch.from_numpy(arrays[f"adam.{i}.{k}"].copy())
            if k == "step":
                check(
                    x.ndim == 0 and x.item() == step and x.dtype == torch.float32,
                    "step mismatch",
                )
            else:
                check(x.shape == par.shape and x.dtype == par.dtype, "moment shape")
                x = x.to(par.device)
            opt.state[par][k] = x


def verify_blocks(checkpoints, steps):
    files = checkpoints.candidates()
    check(sorted(files) == steps, "missing or extra checkpoint")
    for index in steps:
        rows = files[index]
        check(
            len(rows) == 2
            and {r[2] for r in rows} == {"primary", "backup"}
            and rows[0][1] == rows[1][1],
            "checkpoint replica set",
        )
        for path, h, _ in rows:
            check(digest(path) == h, "checkpoint content changed")
        cp.decode(rows[0][0].read_bytes(), checkpoints.signature, index)
    return files


def replay_missing_copy(checkpoints, step):
    # A stopped process may have published to only one of the two independent vaults.
    from scripts import spot_model_store as store

    for number, rows in checkpoints.candidates().items():
        check(number <= step, "later unreadable block; preserve for inspection")
        if len(rows) == 1:
            path, h, side = rows[0]
            check(store.digest(path) == h, "damaged only copy")
            cp.decode(path.read_bytes(), checkpoints.signature, number)
            disk = checkpoints.left if side == "backup" else checkpoints.right
            store.publish_file(
                checkpoints.folder(disk) / path.name, source=path, expected=h
            )
        else:
            check(
                len(rows) == 2
                and rows[0][1] == rows[1][1]
                and all(store.digest(path) == h for path, h, _ in rows),
                "inconsistent checkpoint copies",
            )


def train(
    torch,
    disks,
    job,
    identity,
    initial,
    xy,
    select,
    p,
    seed,
    *,
    pick=choose_device,
    notify=None,
):
    """No dropout or stochastic layer. Rebuild each permutation directly from seed and epoch."""
    x, y = xy
    check(
        x.shape == (len(y), model.WIDTH)
        and len(x) > 0
        and len(x) % 8 == 0
        and y.shape == (len(x), 6)
        and p["batch"] % 8 == 0
        and p["batch"] > 0
        and p["epochs"] >= 1
        and 1 <= p["save_every"] <= 24
        and torch.are_deterministic_algorithms_enabled(),
        "training setup",
    )
    torch.manual_seed(seed)
    net = model.network(torch, initial)
    lr = p["lr"]
    opt = adam(torch, net, lr)
    size = p["batch"] // 8
    per = math.ceil(len(x) / (size * 8))
    points = [
        ep * per + j
        for ep in range(p["epochs"])
        for j in (*range(p["save_every"], per, p["save_every"]), per)
    ]
    identity = {
        **identity,
        "torch": str(torch.__version__),
        "seed": seed,
        "rows": len(x),
        "cuda": str(torch.version.cuda),
        "per": per,
        "stride": p["save_every"],
        "epochs": p["epochs"],
        "batch": p["batch"],
        "lr": lr,
        "parameters": [k for k, _ in net.named_parameters()],
    }
    ck = cp.Checkpoints(*disks, job, identity)
    trace = []
    devices = []
    cursor = 0
    with ck.writer():
        found = ck.latest()
        if found is not None:
            cursor, state, arrays = found
            trace, devices = state["trace"], state["devices"]
            check(
                cursor in points
                and len(trace) == cursor // per
                and len(devices) == points.index(cursor) + 1
                and all(d in ("cpu", "cuda") for d in devices),
                "inconsistent checkpoint cursor",
            )
            replay_missing_copy(ck, cursor)
            load_state(torch, net, opt, arrays, cursor)
        print("start", job, "resume", cursor, "of", points[-1], flush=True)
        for boundary in points:
            if boundary <= cursor:
                continue
            epoch = cursor // per
            order = np.random.default_rng(seed + epoch * 1000003).permutation(
                len(x) // 8
            )
            device = pick(torch)
            check(device in ("cpu", "cuda"), "unsupported device")
            if device != next(net.parameters()).device.type:
                values = tensors(net, opt) if cursor else None
                net = net.to(device)
                opt = adam(torch, net, lr)
                if values is not None:
                    load_state(torch, net, opt, values, cursor)
                if device == "cpu":
                    torch.cuda.empty_cache()
            devices.append(device)
            net.train()
            for step in range(cursor, boundary):
                pos = step % per
                groups = order[pos * size : (pos + 1) * size]
                ix = (groups[:, None] * 8 + np.arange(8)).ravel()
                opt.zero_grad(set_to_none=True)
                value = model.loss(
                    torch,
                    net(torch.as_tensor(x[ix], device=device)),
                    torch.as_tensor(y[ix], device=device),
                )
                value.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, foreach=False, error_if_nonfinite=True
                )
                opt.step()
                del value
            cursor = boundary
            arrays = tensors(net, opt)
            if boundary % per == 0:
                watch = model.network(torch)
                restore(
                    torch,
                    watch,
                    {k[6:]: v for k, v in arrays.items() if k.startswith("model.")},
                )
                output = patch.predict(torch, watch.eval(), select[0])
                trace.append(model.metrics(model.decode([output]), select[1]))
            h = ck.save(cursor, {"devices": devices, "trace": trace}, arrays)
            print("saved", job, cursor, device, h[:12], flush=True)
            if notify:
                notify(cursor)
        files = verify_blocks(ck, points)
        best = 1 + min(range(len(trace)), key=lambda i: trace[i]["score"])
        source = files[best * per][0][0].read_bytes()
        _, _, arrays = cp.decode(source, ck.signature, best * per)
        chosen = {k[6:]: v for k, v in arrays.items() if k.startswith("model.")}
        cpu = model.network(torch)
        restore(torch, cpu, chosen)
        cal = patch.predict(torch, cpu.eval(), select[0])
        check(
            model.metrics(model.decode([cal]), select[1]) == trace[best - 1],
            "selection readback",
        )
        counts = {"cpu": 0, "cuda": 0}
        for i, (n, device) in enumerate(zip(points, devices, strict=True)):
            counts[device] += n - (points[i - 1] if i else 0)
        check(sum(counts.values()) == p["epochs"] * per, "optimizer update count")
        return chosen, {
            "seed": seed,
            "job": job,
            "identity": ck.signature,
            "trace": trace,
            "steps": counts,
            "epoch": best,
            "replicas_per_disk": len(points),
            "devices": devices,
        }
