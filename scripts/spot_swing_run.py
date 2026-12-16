"""Finite, isolated research run. A restart revalidates parents and reads training checkpoints."""

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_train_scratch as scratch

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path("artifacts/dec15-swing-v1")
PYTHON = PROJECT / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"


def stamp():
    return datetime.now(UTC).isoformat()


def run():
    store.require(
        sys.platform == "win32"
        and PYTHON.is_file()
        and Path.cwd().resolve() == PROJECT
        and len(sys.argv) == 1,
        "start only from the research checkout without arguments",
    )
    with store.exclusive(ROOT / "pipeline.lock"):
        if (ROOT / "research-receipt.json").exists():
            print("Already evaluated. No changes.")
            return 0
        folder = store.safe_path(
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        folder.mkdir(parents=True, exist_ok=False)
        for phase, module, call in (
            ("train", "fit", "run()"),
            ("fetch-cross", "fit", "fetch('cross')"),
            ("score-cross", "eval", "evaluate('cross')"),
            ("verify-cross", "report", "verify('cross')"),
            ("fetch-recent", "fit", "fetch('recent')"),
            ("score-recent", "eval", "evaluate('recent')"),
            ("verify-recent", "report", "verify('recent')"),
        ):
            fetch = phase.startswith("fetch-")
            code = "import sys; from scripts.spot_train_scratch import _worker,_offline; _worker(False); "
            if not fetch:
                code += "sys.addaudithook(_offline); "
            code += f"from scripts import spot_swing_{module} as study; study.{call}"
            log = folder / (phase + ".log")
            start = time.monotonic()
            with scratch.scratch() as temp, log.open("xb", buffering=0) as stream:
                proc = subprocess.Popen(
                    [str(PYTHON), "-s", "-B", "-X", "utf8", "-u", "-c", code],
                    cwd=PROJECT,
                    env=scratch.environment(temp),
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW
                    | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                )
                state = {
                    "phase": phase,
                    "started": stamp(),
                    "scratch": temp.drive,
                    "controller": os.getpid(),
                    "worker": proc.pid,
                    "execution": "none",
                    "promotion": False,
                    "network": fetch,
                }
                try:
                    store.publish_file(
                        folder / (phase + "-start.json"), data=store.encode(state)
                    )
                    print(phase, proc.pid, temp.drive, state["started"], flush=True)
                finally:
                    rc = proc.wait()
            state.update(
                finished=stamp(),
                exit_code=rc,
                scratch_removed=not temp.exists(),
                log_sha256=store.digest(log),
                elapsed_seconds=round(time.monotonic() - start, 2),
            )
            store.publish_file(folder / (phase + "-end.json"), data=store.encode(state))
            print(phase, "exit", rc, state["elapsed_seconds"], flush=True)
            if rc or temp.exists():
                return rc or 1
        store.require(
            (ROOT / "research-receipt.json").is_file(), "missing final readback"
        )
        return 0


if __name__ == "__main__":
    sys.exit(run())
