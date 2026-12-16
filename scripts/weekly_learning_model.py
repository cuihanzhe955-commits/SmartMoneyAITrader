"""Small, reproducible multi-task weekly ensemble. No service or account dependencies."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

from scripts.weekly_learning_data import FIRST, WEEK, mature
from scripts.weekly_rank_model import N

# Configure before importing torch in the isolated research process.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


class DeviceBusy(RuntimeError):
    """Explicit GPU mode should pause, not silently change the requested backend."""


def gpu_room():
    binary = "nvidia-smi"
    if os.name == "nt":
        binary = str(Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe")
    try:
        raw = subprocess.run(
            [binary, "--id=0", "--query-gpu=temperature.gpu,utilization.gpu,memory.free",
             "--format=csv,noheader,nounits"], timeout=6, check=True, capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.decode("ascii")
        temp, load, free = map(int, raw.strip().split(","))
    except (OSError, ValueError, subprocess.SubprocessError):
        return False, "telemetry unavailable"
    return (0 < temp <= 81 and 0 <= load <= 90 and free >= 2048,
            f"{temp} C | {load}% | {free} MiB free")


def device_for(requested):
    if requested not in ("cpu", "auto", "cuda"):
        raise ValueError("Unexpected compute device")
    if requested == "cpu":
        return "cpu", "explicit CPU"
    ok, note = gpu_room()
    if ok:
        import torch
        if torch.cuda.is_available():
            return "cuda", note
        note = "CUDA unavailable"
    if requested == "cuda":
        raise DeviceBusy(note)
    return "cpu", note


def inputs_for_fit(days, spec):
    """CPU initialization shared across backends. Each date has total weight one."""
    import numpy as np
    if len(days) < 40:
        raise ValueError("Insufficient eligible weeks")
    x, y, weights, block_ids = [], [], [], []
    last = None
    for d, rows in days:
        if (d < FIRST or (d-FIRST) % WEEK or (last and d <= last)
                or not rows or len({r[0] for r in rows}) != len(rows)):
            raise ValueError("Training calendar or duplicates")
        last = d
        for _, features, labels in rows:
            x.append(features)
            y.append(labels)
            weights.append(1 / len(rows))
            block_ids.append((d-FIRST) // WEEK // spec["block_weeks"])
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (x.shape != (len(w), 2*N) or y.shape != (len(w), 5)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isin(y[:, 4], (0., .5, 1.)).all()):
        raise ValueError("Malformed training row")

    def normalize(a):
        avg = np.average(a, axis=0, weights=w)
        scale = np.sqrt(np.average((a-avg)**2, axis=0, weights=w))
        scale[scale < 1e-12] = 1.
        return (a-avg)/scale, avg.tolist(), scale.tolist()

    x, xm, xs = normalize(x)
    y[:, :4], ym, ys = normalize(y[:, :4])
    rng = np.random.default_rng(spec["seed"])
    members, hidden = spec["members"], spec["hidden"]
    block = rng.exponential(size=(members, max(block_ids)+1))
    boot = block[:, block_ids] * w[None, :]
    boot /= boot.sum(axis=1, keepdims=True)
    init = [rng.standard_normal((members, 2*N, hidden))/(2*N)**.5,
            np.zeros((members, 1, hidden)),
            rng.standard_normal((members, hidden, 5))/hidden**.5,
            np.zeros((members, 1, 5))]
    meta = dict(dates=len(days), observations=len(w), first=str(days[0][0]),
                last_decision=str(last), latest_bar=str(mature(last)),
                x_mean=xm, x_scale=xs, y_mean=ym, y_scale=ys)
    return meta, np.clip(x, -4, 4), y, boot, init


def fit(days, spec, device):
    """Train every member with autodiff in one process. Timing is never part of a model ID."""
    import torch
    import torch.nn.functional as F
    if device not in ("cuda", "cpu"):
        raise ValueError("Call device_for first")
    cuda = device == "cuda"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(.10, 0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    meta, x, y, boot, init = inputs_for_fit(days, spec)

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)
    features = tensor(x).expand(spec["members"], -1, -1)
    labels = tensor(y).expand(spec["members"], -1, -1)
    weights = tensor(boot)
    params = [tensor(a).requires_grad_() for a in init]
    optimizer = torch.optim.AdamW(params, lr=spec["learning_rate"],
                                  weight_decay=spec["weight_decay"], foreach=False, fused=False)
    for _ in range(spec["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        a, b, c, e = params
        hidden = torch.tanh(torch.bmm(features, a) + b)
        scores = torch.bmm(hidden, c) + e
        size = F.smooth_l1_loss(scores[..., :4], labels[..., :4], reduction="none").mean(-1)
        rank = F.binary_cross_entropy_with_logits(scores[..., 4], labels[..., 4], reduction="none")
        loss = ((size + .2 * rank) * weights).sum()
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss).item() or not all(torch.isfinite(p).all().item() for p in params):
        raise ValueError("Nonfinite fit stopped")
    meta["parameters"] = [p.detach().cpu().tolist() for p in params]
    if cuda:
        torch.cuda.synchronize()
    telemetry = dict(device=device, version=str(torch.__version__), seconds=time.perf_counter()-start,
                     peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                     observations=meta["observations"])
    return meta, telemetry


def predict(model, x):
    """Portable inference uses numeric arrays only. No unpickling or model code loading."""
    import numpy as np
    a, b, c, e = [np.asarray(p, dtype=np.float64) for p in model["parameters"]]
    m = len(a)
    if (a.shape != (16, 2*N, 16) or b.shape != (m, 1, 16)
            or c.shape != (m, 16, 5) or e.shape != (m, 1, 5)):
        raise ValueError("Unexpected ensemble shape")
    xs, ys = np.asarray(model["x_scale"]), np.asarray(model["y_scale"])
    z = np.asarray(x, dtype=np.float64)
    if (z.ndim != 2 or z.shape[1] != 2*N or xs.shape != (2*N,) or ys.shape != (4,)
            or np.any(xs <= 0) or np.any(ys <= 0)
            or not all(np.isfinite(v).all() for v in (a,b,c,e,xs,ys,z))):
        raise ValueError("Invalid scales, weights or inputs")
    z = np.clip((z - model["x_mean"]) / xs, -4, 4)
    y = np.tanh(z @ a + b) @ c + e
    y[..., :4] = y[..., :4] * ys + model["y_mean"]
    y[..., 1] = np.clip(y[..., 1], 0, 1)
    y[..., 4] = 1 / (1 + np.exp(-np.clip(y[..., 4], -60, 60)))
    if not np.isfinite(y).all():
        raise ValueError("Invalid ensemble output")
    return y
