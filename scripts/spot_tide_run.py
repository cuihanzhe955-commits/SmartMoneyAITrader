"""Finite, isolated research run. A restart revalidates parents and reads training checkpoints."""

import http.client
import os
import ssl
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_train_scratch as scratch

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path("artifacts/dec16-tide-v1")
PYTHON = PROJECT / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"


def stamp():
    return datetime.now(UTC).isoformat()


def fetch_retry():
    """Repeat only transient transport failures. Integrity errors always stop the run."""
    from scripts import spot_tide_fit as fit

    for attempt in range(3):
        try:
            fit.fetch()
            return
        except ValueError as exc:
            cause = exc.__cause__
            if (
                attempt == 2
                or not isinstance(cause, (OSError, http.client.IncompleteRead))
                or isinstance(cause, ssl.SSLCertVerificationError)
                or not str(exc).startswith("tide archive unavailable at ")
            ):
                raise
            print(
                "retry after verified pairs",
                attempt + 1,
                type(cause).__name__,
                flush=True,
            )
            time.sleep(10 * (attempt + 1))


def run():
    store.require(
        sys.platform == "win32"
        and PYTHON.is_file()
        and Path.cwd().resolve() == PROJECT
        and len(sys.argv) == 1,
        "start only from the research checkout without arguments",
    )
    with store.exclusive(ROOT / "pipeline.lock"):
        if (ROOT / "day-receipt.json").exists():
            print("Already evaluated. No changes.")
            return 0
        folder = store.safe_path(
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        folder.mkdir(parents=True, exist_ok=False)
        primary = (
            ("train", "fit", "run()"),
            ("fetch-history", "run", "fetch_retry()"),
            ("score", "eval", "evaluate()"),
            ("verify", "report", "verify()"),
        )
        supplemental = (
            ("fetch-day", "supplement", "fetch()"),
            ("verify-day", "supplement", "evaluate()"),
        )
        stages = (
            supplemental
            if (ROOT / "research-receipt.json").exists()
            else primary + supplemental
        )
        for phase, module, call in stages:
            fetch = phase.startswith("fetch-")
            code = "import sys; from scripts.spot_train_scratch import _worker,_offline; _worker(False); "
            if not fetch:
                code += "sys.addaudithook(_offline); "
            code += f"from scripts import spot_tide_{module} as study; study.{call}"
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
                    | (
                        subprocess.BELOW_NORMAL_PRIORITY_CLASS
                        if fetch
                        else subprocess.NORMAL_PRIORITY_CLASS
                    ),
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
                    "priority": "below-normal" if fetch else "normal",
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
            (ROOT / "research-receipt.json").is_file()
            and (ROOT / "day-receipt.json").is_file(),
            "missing final readback",
        )
        return 0


if __name__ == "__main__":
    sys.exit(run())
