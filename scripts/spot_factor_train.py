"""Train market and coin heads with mirrored checkpoints, retaining sealed trainer semantics."""

import math
import time

import numpy as np

from scripts import spot_factor_model as model
from scripts import spot_model_checkpoint as cp
from scripts import spot_paced_gpu as capacity
from scripts import spot_patch_model as patch
from scripts.spot_model_store import require as check
from scripts.spot_spread_train import (
    adam,
    load_state,
    replay_missing_copy,
    restore,
    tensors,
    verify_blocks,
)


def device_for_block(torch):
    """Record admission per block so CUDA availability isn't mistaken for actual use."""
    raw = capacity.sample()
    mode = capacity.decide(raw)
    device = "cuda" if mode != "wait" and torch.cuda.is_available() else "cpu"
    if device == "cuda" and mode == "paced":
        time.sleep(0.35)
    # Only write the documented numeric and thermal fields, never arbitrary tool output.
    fields = [s.strip() for s in raw.split(",")]
    display = (
        [int(x) for x in fields[:4]]
        if len(fields) == 6
        and all(x.isascii() and x.isdecimal() and len(x) < 9 for x in fields[:4])
        else []
    )
    print("admission", mode, device, "temp,margin,load,free_MB", display, flush=True)
    return device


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
    pick=device_for_block,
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
