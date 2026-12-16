"""Portable, numeric CPU/CUDA parity probe. Never registers a model."""
import argparse
from datetime import datetime, timezone
from statistics import median
import time

from scripts.weekly_learning_cycle import offline, engine, trial
from scripts.weekly_learning_data import D0, ROOT, WEEK, protocol, development
from scripts.weekly_learning_model import device_for, predict, DeviceBusy
from scripts.weekly_learning_store import encode, publish


def compare(panel, spec, d, device):
    import numpy as np
    ref, stats = trial(panel, d, spec, None, "cpu", spec["data_sha"], engine())
    device, room = device_for(device)
    new, info = trial(panel, d, spec, None, device, spec["data_sha"], engine())
    rows = [features for _, features, _ in panel.fitting_rows(d)[-1][1]]
    a, b = [predict(pack["model"], rows) for pack in (ref, new)]
    delta = float(np.max(np.abs(a - b)))
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-8)
    for before, after in zip(ref["forecasts"], new["forecasts"], strict=True):
        if before["targets"] != after["targets"] or before["reason"] != after["reason"]:
            raise ValueError("Device changed an allocation or reason")
        for key in ("votes", "passes"):
            if (before["confidence"] or {}).get(key) != (after["confidence"] or {}).get(key):
                raise ValueError("Confidence mismatch")
        for s, head in before["heads"].items():
            np.testing.assert_allclose(head, after["heads"][s], rtol=1e-7, atol=1e-8)
    if ref["calibration"] != new["calibration"]:
        raise ValueError("Calibration mismatch")
    return dict(decision=str(d), max_absolute_error=delta, ballots_and_targets_match=True,
                device_capacity=room, reference=stats, comparison=info)


def run(device):
    import torch
    started = time.perf_counter()
    panel = development()
    spec = protocol()
    read_seconds = time.perf_counter() - started
    actual, room = device_for(device)
    print("backend:", actual, room, flush=True)
    if actual == "cuda":
        print(torch.cuda.get_device_name(0), torch.version.cuda, flush=True)
    # Warm first. Timings include preparation, gradient descent, device sync and copying weights.
    warm = compare(panel, spec, D0, actual)
    cases = []
    for i in (0, 97, 194):
        row = compare(panel, spec, D0+i*WEEK, actual)
        cases.append(row)
        print(row, flush=True)
    data = dict(engine=engine(), version=str(torch.__version__), device=actual, warmup=warm,
                archive_seconds=read_seconds, measured=cases, development_only=True)
    for k in ("reference", "comparison"):
        data[k+"_seconds_median"] = median(c[k]["seconds"] for c in cases)
    data["speedup"] = data["reference_seconds_median"]/data["comparison_seconds_median"]
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name = ROOT / f"benchmark-{actual}-{now}.json"
    publish(name, encode(data))
    print("parity OK", name, "ratio", round(data["speedup"], 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compare", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    offline()
    try:
        run(args.compare)
    except DeviceBusy as exc:
        print("Deferred GPU run:", exc)
        raise SystemExit(75)
