"""Bounded read-only telemetry and pacing for an isolated CUDA training child."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

FIELDS = (
    "temperature.gpu,temperature.gpu.tlimit,utilization.gpu,memory.free,"
    "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
)


def sample():
    try:
        smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
        return (
            subprocess.run(
                [
                    str(smi),
                    "--id=0",
                    "--query-gpu=" + FIELDS,
                    "--format=csv,noheader,nounits",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            .stdout.decode("ascii")
            .strip()
        )
    except (KeyError, AttributeError, ValueError, OSError, subprocess.SubprocessError):
        return ""


def decide(text: str) -> str:
    if not isinstance(text, str) or len(text.strip().splitlines()) != 1:
        return "wait"
    fields = [s.strip() for s in text.strip().split(",")]
    if len(fields) != 6 or fields[4:] != ["Not Active", "Not Active"]:
        return "wait"
    if not all(s.isascii() and s.isdecimal() and len(s) <= 8 for s in fields[:4]):
        return "wait"
    temp, margin, load, free = map(int, fields[:4])
    if not (
        1 <= temp <= 83 and 3 <= margin <= 120 and 0 <= load <= 90 and free >= 2048
    ):
        return "wait"
    if temp <= 81 and margin >= 4:
        return "full"
    return "paced" if load <= 85 else "wait"


class Pacer:
    """Sample every optimizer block. Invalid telemetry is never treated as permission."""

    def __init__(self, read, *, now=time.monotonic, sleep=time.sleep, budget=1800.0):
        self.read, self.now, self.sleep = read, now, sleep
        self.remaining = float(budget)
        self.last_log = -float("inf")
        self.mode = None
        self.samples = {"full": 0, "paced": 0, "wait": 0}
        self.elapsed_wait = 0.0

    def poll(self, *, force=False):
        # All calls (forced or not) collect a new synchronized measurement.
        while True:
            raw = self.read()
            mode = decide(raw)
            self.samples[mode] += 1
            now = self.now()
            if (
                now - self.last_log >= 30
                or self.mode is None
                or (mode != self.mode and now - self.last_log >= 5)
            ):
                print(
                    "GPU",
                    mode,
                    raw.strip() if mode != "wait" else "capacity unavailable",
                    "samples",
                    self.samples,
                    "cooldown_s",
                    round(self.elapsed_wait),
                    flush=True,
                )
                self.last_log = now
            self.mode = mode
            if mode == "full":
                return
            if mode == "paced":
                self.sleep(0.35)
                return
            if not self.remaining > 0:
                raise RuntimeError(
                    "GPU margin unavailable; retain checkpoints for later"
                )
            delay = min(2.0, self.remaining)
            self.sleep(delay)
            spent = max(delay, self.now() - now)
            self.remaining -= spent
            self.elapsed_wait += spent


def prepare_cuda():
    """Match the original deterministic optimizer and VRAM cap. Never change device settings."""
    from scripts import spot_netprofit_train as train

    def probe():
        train.data.yield_for_desk()
        return sample()

    room = Pacer(probe)
    room.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.15)
    return torch, room
