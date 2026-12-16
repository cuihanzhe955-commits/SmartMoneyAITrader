"""Process-death recovery drill with real CUDA, AdamW moments and dropout.

Only the child process started by this invocation is ever terminated.
Usage: run this module in the same local offline CUDA environment as training.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import time

import numpy as np

from scripts import spot_flow_train as teacher
from scripts import spot_model_backup as backup
from scripts import spot_model_store as store
from scripts import spot_model_training as training
from scripts import spot_netprofit_train as tr
from scripts.spot_filter_run import offline
from scripts.spot_model_checkpoint import Checkpoints

require = store.require


def network(torch):
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(144, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 6)
    )


def sample():
    f = backup.PREVIOUS[-1] / "inputs/2022-01.npz"
    rec = f.parent / "receipt.json"
    require(
        store.digest(rec) == teacher.RECEIPT
        and store.digest(f) == backup.read(rec)["months"]["2022-01"]["sha256"],
        "reference changed",
    )
    with np.load(f, allow_pickle=False) as source:
        rows = {k: source[k][:8192] for k in source.files}
    x = teacher.transform(rows["X"], teacher.normalizer(rows["X"]), "flow")
    y = teacher.labels(rows)
    ids = {
        "source": store.digest(__file__),
        "objective": store.digest(teacher.__file__),
        "x": store.sha(x.tobytes()),
        "y": store.sha(y.tobytes()),
        "purpose": "dropout-recovery-drill",
    }
    return x, y, ids


def folder(key):
    require(len(key) == 12 and all(k in "0123456789abcdef" for k in key), "bad drill id")
    return backup.RUN / "checks" / ("drill-" + key)


def child(mode, key):
    require(mode in ("before_kill", "compare"), "bad drill mode")
    root = folder(key)
    x, y, identity = sample()
    torch, room = tr.prepare_cuda()
    x = torch.as_tensor(x, device="cuda")
    y = torch.as_tensor(y, device="cuda")
    # On restart ignore the original primary entirely, leaving it intact.
    # A fresh, empty vault must rebuild from the independent disk alone.
    stores = (
        backup.open_pair()
        if mode == "before_kill"
        else (store.Vault(root / "replacement", create=True), store.Vault(backup.BACKUP))
    )

    def run(suffix, callback=None):
        return training.fit(
            torch,
            room,
            stores,
            "drill-" + key + "-" + suffix,
            identity,
            network,
            teacher.loss,
            x,
            y,
            seed=21239,
            epochs=3,
            batch=512,
            every=5,
            notify=callback,
        )

    if mode == "before_kill":

        def at_step(step, state, h):
            if step == 5:
                store.publish_file(
                    root / "pause.json",
                    data=store.encode(
                        {
                            "pid": os.getpid(),
                            "parent_pid": os.getppid(),
                            "step": step,
                            "hash": h,
                            "cursor": state["next_batch"],
                        }
                    ),
                )
                # Windows venv launches a second Python process. Terminate only
                # this interpreter, without unwinding Python finally blocks.
                if sys.stdin.buffer.readline() == (key + "\n").encode("ascii"):
                    os._exit(91)
                raise RuntimeError("parent failed to interrupt this drill")

        run("resume", at_step)
        raise RuntimeError("missed kill point")
    resumed, rs = run("resume")
    reference, plain = run("continuous")
    require(
        rs["resume_step"] == 5
        and rs["recovery"]["copies"] == ["backup"]
        and rs["updates_this_run"] == 43
        and plain["updates_this_run"] == 48
        and rs["last_step"] == plain["last_step"] == 48
        and rs["curve"] == plain["curve"],
        "wrong update history",
    )
    with torch.inference_mode():
        a, b = resumed(x), reference(x)
        require(torch.equal(a, b), "predictions changed after resuming")
    states = []
    for model, record in ((resumed, rs), (reference, plain)):
        detail = training.describe(torch, model, 0.0015, 3, 21239, 8, 512, len(x), identity)
        cp = Checkpoints(*stores, record["job"], detail)
        ck = cp.latest()
        require(cp.recovery["copies"] == ["primary", "backup"] and ck[0] == 48, "checkpoint not mirrored")
        states.append(ck)
    arrays1, arrays2 = states[0][2], states[1][2]
    require(
        arrays1.keys() == arrays2.keys()
        and all(np.array_equal(arrays1[k], arrays2[k]) for k in arrays1)
        and states[0][1] == states[1][1],
        "optimizer, RNG or tensor mismatch",
    )
    same, again = run("resume")
    require(
        again["updates_this_run"] == 0
        and all(torch.equal(p, q) for p, q in zip(same.parameters(), resumed.parameters(), strict=True)),
        "finished seed was retrained",
    )
    report = {
        "pass": True,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "controlled_shutdown": backup.read(root / "exit.json"),
        "source": "backup-only-to-new-primary",
        "restarted_pid": os.getpid(),
        "rows": len(x),
        "resume": rs,
        "continuous": plain,
        "complete_reopen_updates": 0,
        "state_tensors": len(arrays1),
        "adam_tensors": sum(k.startswith("opt.") for k in arrays1),
        "max_prediction_gap": float((a - b).abs().max().item()),
        "prediction_sha": store.sha(a.cpu().numpy().tobytes()),
        "versions_in_sync": True,
        "live": False,
    }
    store.publish_file(root / "comparison.json", data=store.encode(report))
    print(
        "CUDA interrupt/restart OK",
        len(arrays1),
        rs["resume_step"],
        plain["last_step"],
        report["max_prediction_gap"],
        flush=True,
    )


def parent():
    key = secrets.token_hex(6)
    dest = folder(key)
    dest.mkdir(exist_ok=False)
    print("drill", key, flush=True)

    def cmd(mode):
        return [sys.executable, "-s", "-B", "-X", "utf8", "-u", "-m", "scripts.spot_model_drill", mode, key]

    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    with (dest / "process.log").open("xb") as f:
        with subprocess.Popen(
            cmd("before_kill"), stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT, creationflags=flags
        ) as proc:
            try:
                deadline = time.monotonic() + 480
                receipt = dest / "pause.json"
                while not receipt.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.10)
                require(proc.poll() is None and receipt.exists(), "training child missing; see process.log")
                note = backup.read(receipt)
                require(
                    proc.pid in {note["pid"], note["parent_pid"]}
                    and note["step"] == 5
                    and note["cursor"] == 5,
                    "wrong process",
                )
                proc.stdin.write((key + "\n").encode("ascii"))
                proc.stdin.flush()
                rc = proc.wait(timeout=20)
                require(rc == 91, "expected forced termination")
                store.publish_file(dest / "exit.json", data=store.encode({"exit": rc, **note}))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=20)
        subprocess.run(
            cmd("compare"),
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            check=True,
            timeout=600,
        )
    report = backup.read(dest / "comparison.json")
    require(report["pass"] and report["max_prediction_gap"] == 0, "failed restart")
    print(
        json.dumps(
            {
                "resumed": report["resume"]["resume_step"],
                "tensors": report["state_tensors"],
                "gpu": report["device"],
                "prediction_gap": report["max_prediction_gap"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    sys.addaudithook(offline)
    if len(sys.argv) == 1:
        parent()
    else:
        child(*sys.argv[1:])
