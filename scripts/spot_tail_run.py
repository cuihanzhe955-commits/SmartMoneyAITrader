"""One low-priority, finite local run. Re-entering after interruption validates and resumes."""

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_train_scratch as scratch

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/dec15-tail-v1"
PYTHON = PROJECT / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
STAGES = {
    "train": "from scripts.spot_tail_fit import run; run()",
    "fetch": "from scripts.spot_tail_data import fetch; fetch()",
    "score": "from scripts.spot_tail_eval import evaluate; evaluate()",
    "verify": "from scripts.spot_tail_eval import verify; verify()",
}


def command(stage):
    # Only the public archive client gets sockets, after the weights are immutable.
    code = (
        "import sys\nfrom scripts.spot_train_scratch import _worker, _offline\n_worker(False)\n"
        + ("" if stage == "fetch" else "sys.addaudithook(_offline)\n")
        + STAGES[stage]
    )
    return [str(PYTHON), "-s", "-B", "-X", "utf8", "-u", "-c", code]


def stamp():
    return datetime.now(UTC).isoformat()


def run():
    store.require(
        sys.platform == "win32"
        and PYTHON.is_file()
        and Path.cwd().resolve() == PROJECT,
        "wrong environment",
    )
    store.require(
        len(sys.argv) == 1,
        "this one-shot pipeline accepts no account or mode arguments",
    )
    start = time.monotonic()
    with store.exclusive(ROOT / "pipeline.lock"):
        if (ROOT / "verified.json").exists():
            print(
                "Sealed result already present. No retraining or new evaluation.",
                flush=True,
            )
            return 0
        folder = store.safe_path(
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        folder.mkdir(parents=True, exist_ok=False)
        for stage in STAGES:
            log = folder / (stage + ".log")
            with scratch.scratch() as temp, log.open("xb", buffering=0) as stream:
                proc = subprocess.Popen(
                    command(stage),
                    cwd=PROJECT,
                    env=scratch.environment(temp),
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW
                    | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                )
                state = {
                    "started": stamp(),
                    "phase": stage,
                    "worker": proc.pid,
                    "controller": os.getpid(),
                    "scratch": temp.drive,
                    "execution": "none",
                    "promotion": False,
                }
                try:
                    store.publish_file(
                        folder / (stage + "-start.json"), data=store.encode(state)
                    )
                    print(stage, proc.pid, temp.drive, stamp(), flush=True)
                finally:
                    rc = proc.wait()
            state.update(
                finished=stamp(),
                exit_code=rc,
                log_sha256=store.digest(log),
                scratch_removed=not temp.exists(),
                elapsed_total_s=round(time.monotonic() - start, 2),
            )
            store.publish_file(folder / (stage + "-end.json"), data=store.encode(state))
            print(stage, "exit", rc, state["elapsed_total_s"], flush=True)
            if rc or temp.exists():
                return rc or 1
        store.require((ROOT / "verified.json").is_file(), "missing final readback")
        return 0


if __name__ == "__main__":
    sys.exit(run())
