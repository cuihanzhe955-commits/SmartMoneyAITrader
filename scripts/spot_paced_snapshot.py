"""Reproducible, namespaced copy of the sealed study for a capacity-only restart.

No in-place source edits or monkeypatching. An old attempt must have explicitly
ended in a cooling timeout before the alternate training job can launch.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_tide_fit as base

ROOT = Path("artifacts/dec16_paced_v1")
PACKAGE = "artifacts.dec16_paced_v1"
ORIGINAL = Path("artifacts/dec16-tide-v1")
FIRST = ORIGINAL / "runs/20261216T031431-5812"
MODULES = ("archives", "day", "fit", "eval", "report", "supplement", "run")
SUPPORT = [
    Path("scripts/spot_paced_gpu.py"),
    Path("scripts/spot_paced_snapshot.py"),
    Path("tests/test_spot_paced_gpu.py"),
    Path("tests/test_spot_paced_snapshot.py"),
]
check = store.require
TIMEOUT = "GPU still busy or hot; resume from a verified checkpoint"
GATE = """    from scripts.weekly_learning_model import gpu_room

    gate = CoolingWindow(gpu_room)
    gate()
    torch, room = train.prepare_cuda()
    room.probe = gate"""
REPLACEMENT = """    from scripts import spot_paced_gpu

    torch, room = spot_paced_gpu.prepare_cuda()"""


def load(path):
    return json.loads(store.safe_path(path).read_bytes())


def once(s, old, new):
    check(s.count(old) == 1, "unexpected frozen source shape")
    return s.replace(old, new)


def ready(folder=FIRST, original=ORIGINAL):
    """Fail closed for an interruption, stale evidence or a non-thermal failure."""
    start = load(folder / "train-start.json")
    end = load(folder / "train-end.json")
    check(
        all(end[k] == v for k, v in start.items())
        and end["phase"] == "train"
        and end["exit_code"] != 0
        and end["scratch_removed"] is True
        and end["network"] is False
        and end["execution"] == "none"
        and end["promotion"] is False,
        "not a cleanly terminated offline training failure",
    )
    path = store.safe_path(folder / "train.log")
    check(store.digest(path) == end["log_sha256"], "original log digest")
    tail = path.read_text(encoding="utf8").strip().splitlines()
    check(tail and tail[-1] == "ValueError: " + TIMEOUT, "not a thermal timeout")
    check(
        not any(
            (original / k).exists()
            for k in (
                "sealed.json",
                "public",
                "archives.json",
                "daily-klines",
                "research-receipt.json",
                "result.json",
                "forecasts.npz",
                "day-receipt.json",
            )
        ),
        "original model or holdout already exists",
    )
    check(
        len(list((original / "runs").glob("*/train-start.json"))) == 1,
        "another original attempt exists",
    )
    return True


def files():
    """Generate only routing/thermal changes. Every price, training and decision rule is inherited."""
    p = base.plan()
    prior = load(ORIGINAL / "test-proof.json")
    check(
        prior["code"] == base.code()
        and prior["rc"] == 0
        and prior["stable"]
        and not prior["network"]
        and prior["cleaned"],
        "original code or evidence drift",
    )
    # Separate identity for the runtime, even if an earlier checkpoint exists.
    p["scheduler"] = {
        "original": base.LOCK,
        "gpu": store.digest(store.safe_path(SUPPORT[0])),
        "manifest": store.digest(store.safe_path(SUPPORT[1])),
        "description": "independent CUDA retry with T.Limit, utilization, throttle and VRAM admission",
        "same_experiment": True,
    }
    protocol = store.encode(p)
    out = {
        ROOT / "protocol.json": protocol,
        ROOT / "diagnosis.json": store.safe_path(
            ORIGINAL / "diagnosis.json"
        ).read_bytes(),
        ROOT / "__init__.py": b'"""Read-only derived CUDA study modules."""\n',
    }
    for name in MODULES:
        original = Path("scripts") / ("spot_tide_" + name + ".py")
        s = store.safe_path(original).read_text(encoding="utf8")
        for m in (*MODULES, "{module}"):
            s = s.replace(
                "from scripts import spot_tide_" + m + " as ",
                "from " + PACKAGE + " import " + m + " as ",
            )
        s = s.replace(ORIGINAL.as_posix(), ROOT.as_posix()).replace(
            "tide16-", "pace16-"
        )
        if name == "fit":
            s = once(s, GATE, REPLACEMENT)
            s = once(s, "from scripts import spot_netprofit_train as train\n", "")
            s = once(s, base.LOCK, store.sha(protocol))
            # Keep the complete parent source in the snapshot. Also hash all
            # derived modules and the capacity policy and checks.
            line = '        ROOT / "diagnosis.json",'
            lines = ['        *sorted(ROOT.glob("*.py")),']
            lines.extend(f'        Path("{f.as_posix()}"),' for f in SUPPORT)
            s = once(s, line, line + "\n" + "\n".join(lines))
        if name == "run":
            s = once(
                s,
                "Path(__file__).resolve().parents[1]",
                "Path(__file__).resolve().parents[2]",
            )
            # The original and derived jobs share the original controller lock
            # as well as separate result directories. No concurrent GPU retry.
            s = once(
                s,
                '    with store.exclusive(ROOT / "pipeline.lock"):',
                "    from scripts import spot_paced_snapshot as snapshot\n"
                '    with store.exclusive(snapshot.ORIGINAL / "pipeline.lock"), store.exclusive(ROOT / "pipeline.lock"):\n'
                "        snapshot.ready()\n"
                "        snapshot.verify()",
            )
        target = ROOT / (name + ".py")
        compile(s, str(target), "exec")
        out[target] = s.encode("utf8")
    return out


def verify():
    expected = files()
    for f, payload in expected.items():
        check(
            store.digest(store.safe_path(f)) == store.sha(payload),
            "derived source drift",
        )
    check(
        set(ROOT.glob("*.py")) == {p for p in expected if p.suffix == ".py"},
        "unexpected module",
    )
    return True


def stage():
    for f in SUPPORT:
        check(store.safe_path(f).is_file(), "missing capacity code")
    for path, payload in files().items():
        store.publish_file(path, data=payload)
    verify()


if __name__ == "__main__":
    stage()
