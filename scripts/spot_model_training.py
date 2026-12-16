"""Resumable single-GPU AdamW loop. No torch serialization, network or account APIs."""

from __future__ import annotations

import math
import time

from scripts import spot_model_store as store
from scripts.spot_model_checkpoint import Checkpoints

require = store.require
OPT_KEYS = ("step", "exp_avg", "exp_avg_sq")


def describe(torch, model, lr, epochs, seed, group, batch, rows, inputs):
    """Bind optimizer, model layout, data, objective, software and compute identity."""
    require(
        all(p.is_cuda for p in model.parameters())
        and rows % group == batch % group == 0
        and rows > 0
        and batch > 0
        and epochs > 0
        and isinstance(seed, int),
        "invalid training configuration",
    )
    return {
        "engine": "smat-dense-adamw-1",
        "code": store.digest(__file__),
        "inputs": inputs,
        "seed": seed,
        # state_dict is encoded with sorted keys. Moment slots instead follow
        # registration order, including distinct layers with identical shapes.
        "parameter_order": [name for name, _ in model.named_parameters()],
        "layout": {n: [list(x.shape), str(x.dtype)] for n, x in model.state_dict().items()},
        "epochs": epochs,
        "lr": lr,
        "batch": batch,
        "rows": rows,
        "group": group,
        "optimizer": {
            "name": "AdamW",
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "amsgrad": False,
            "clip": 1.0,
        },
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "device": torch.cuda.get_device_name(0),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def pack(torch, model, optim):
    cpu = {"model." + k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    for i, p in enumerate(model.parameters()):
        values = optim.state[p]
        require(set(values) == set(OPT_KEYS), "unsupported AdamW state")
        for k in OPT_KEYS:
            cpu[f"opt.{i}.{k}"] = values[k].detach().cpu().numpy().copy()
    cpu["rng.cpu"] = torch.get_rng_state().numpy().copy()
    cpu["rng.cuda"] = torch.cuda.get_rng_state(0).numpy().copy()
    return cpu


def unpack(torch, model, optim, tensors, step):
    restored = {}
    for name, target in model.state_dict().items():
        arr = tensors["model." + name]
        require(
            tuple(target.shape) == arr.shape and torch.from_numpy(arr).dtype == target.dtype,
            "incompatible state tensor",
        )
        restored[name] = torch.from_numpy(arr)
    model.load_state_dict(restored, strict=True)
    for i, p in enumerate(model.parameters()):
        state = optim.state[p]
        for k in OPT_KEYS:
            t = torch.from_numpy(tensors[f"opt.{i}.{k}"])
            if k == "step":
                require(
                    t.ndim == 0 and t.item() == step and t.dtype == torch.float32, "optimizer step mismatch"
                )
                state[k] = t
            else:
                require(p.shape == t.shape and t.dtype == p.dtype, "optimizer shape mismatch")
                state[k] = t.to(device=p.device)
    require(
        len(tensors) == len(restored) + len(OPT_KEYS) * len(optim.state) + 2, "unrecognized checkpoint tensor"
    )
    torch.set_rng_state(torch.from_numpy(tensors["rng.cpu"]))
    torch.cuda.set_rng_state(torch.from_numpy(tensors["rng.cuda"]), device=0)


def resume_state(found, steps, epochs):
    if found is None:
        return 0, [], 0.0
    step, state, _ = found
    ep, cursor = divmod(step, steps)
    require(
        0 < step <= steps * epochs
        and ep == len(state["curve"]) == state["epoch"]
        and state["next_batch"] == cursor
        and (cursor or state["sum"] == 0)
        and all(math.isfinite(v) for v in [*state["curve"], state["sum"]]),
        "inconsistent cursor",
    )
    return step, state["curve"], state["sum"]


def fit(
    torch,
    room,
    stores,
    job,
    inputs,
    network,
    criterion,
    x,
    y,
    *,
    seed,
    epochs,
    batch=4096,
    group=8,
    lr=0.0015,
    every=80,
    notify=None,
):
    """Persist at most 'every' updates apart, plus every epoch and final minibatch.

    Random order is regenerated with a separate epoch-specific generator. The
    global CPU and GPU RNG states therefore resume at the exact next minibatch.
    """
    require(x.is_cuda and y.is_cuda and len(x) == len(y) and every >= 1, "GPU-only training")
    require(
        torch.are_deterministic_algorithms_enabled() and not torch.backends.cuda.matmul.allow_tf32,
        "reproducibility guard",
    )
    room.poll(force=True)
    torch.manual_seed(seed)
    model = network(torch).cuda()
    model.train()
    identity = describe(torch, model, lr, epochs, seed, group, batch, len(x), inputs)
    log = Checkpoints(*stores, job, identity)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, foreach=False, fused=False)
    steps = (len(x) + batch - 1) // batch
    offsets = torch.arange(group, device=x.device)
    with log.writer():
        found = log.latest()
        current, curve, total = resume_state(found, steps, epochs)
        resumed = current
        source = log.recovery
        if found is not None:
            unpack(torch, model, opt, found[2], current)
            del found
        for epoch in range(current // steps, epochs):
            order_rng = torch.Generator(device=x.device).manual_seed(seed * 1000003 + epoch)
            order = torch.randperm(len(x) // group, device=x.device, generator=order_rng)
            running = torch.tensor(total, dtype=torch.float64, device=x.device)
            first = current % steps
            for j in range(first, steps):
                if j == first or j % 24 == 0:
                    torch.cuda.synchronize()
                    room.poll()
                    time.sleep(0.004)
                start = j * (batch // group)
                use = order[start : start + batch // group]
                idx = (use[:, None] * group + offsets).flatten()
                opt.zero_grad(set_to_none=True)
                raw = model(x.index_select(0, idx))
                error = criterion(torch, raw, y.index_select(0, idx))
                error.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
                )
                opt.step()
                current += 1
                running += error.detach().double() * len(idx)
                last = j + 1 == steps
                if last or (j + 1) % every == 0:
                    total = running.item()
                    require(math.isfinite(total), "nonfinite training")
                    if last:
                        curve.append(total / len(x))
                        total = 0.0
                    payload = {
                        "curve": curve,
                        "sum": total,
                        "epoch": current // steps,
                        "next_batch": current % steps,
                    }
                    h = log.save(current, payload, pack(torch, model, opt))
                    if notify is not None:
                        notify(current, payload, h)
        require(current == epochs * steps and len(curve) == epochs, "missing updates")
        model.eval()
        return model, {
            "job": job,
            "resume_step": resumed,
            "recovery": source,
            "last_step": current,
            "curve": curve,
            "identity": log.signature,
            "updates_this_run": current - resumed,
        }
