"""Run the sealed study without sockets or desktop windows. Never starts a simulator."""

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_severity_run as setup
from scripts import spot_train_scratch as scratch

ROOT = setup.ROOT


def run():
    store.require(
        os.name == "nt"
        and setup.PROJECT == Path.cwd().resolve()
        and setup.PYTHON.is_file()
        and len(sys.argv) == 1,
        "incorrect environment",
    )
    with store.exclusive(ROOT / "pipeline.lock"):
        store.require(
            all(
                (ROOT / f).is_file()
                for f in (
                    "replicas.json",
                    "archives-cross.json",
                    "archives-recent.json",
                )
            ),
            "missing frozen inputs",
        )
        folder = store.safe_path(
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        folder.mkdir(parents=True, exist_ok=False)
        for phase, module in (("score", "eval"), ("readback", "verify")):
            if phase == "score" and (ROOT / "incident-recheck.json").is_file():
                store.require(
                    all(
                        (ROOT / key / "result.json").is_file()
                        for key in ("cross", "recent")
                    ),
                    "incomplete sealed assessment",
                )
                continue
            start = time.monotonic()
            code = (
                "import sys; from scripts.spot_train_scratch import _worker,_offline; "
                "_worker(False); sys.addaudithook(_offline); "
                f"from scripts.spot_severity_{module} import main; main()"
            )
            log = folder / (phase + ".log")
            with scratch.scratch() as temp, log.open("xb", buffering=0) as dest:
                worker = subprocess.Popen(
                    [str(setup.PYTHON), "-s", "-B", "-X", "utf8", "-u", "-c", code],
                    env=scratch.environment(temp),
                    stdin=subprocess.DEVNULL,
                    stdout=dest,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW
                    | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                )
                record = {
                    "phase": phase,
                    "started": setup.stamp(),
                    "worker": worker.pid,
                    "controller": os.getpid(),
                    "scratch": temp.drive,
                    "network": False,
                    "execution": "none",
                }
                try:
                    store.publish_file(
                        folder / (phase + "-start.json"), data=store.encode(record)
                    )
                    print(phase, worker.pid, temp.drive, record["started"], flush=True)
                finally:
                    rc = worker.wait()
            record.update(
                finished=setup.stamp(),
                exit_code=rc,
                scratch_removed=not temp.exists(),
                elapsed_seconds=round(time.monotonic() - start, 2),
                log_sha256=store.digest(log),
            )
            store.publish_file(
                folder / (phase + "-end.json"), data=store.encode(record)
            )
            print(phase, "exit", rc, record["elapsed_seconds"], flush=True)
            if rc or temp.exists():
                return rc or 1
        store.require((ROOT / "verified.json").is_file(), "incomplete readback")
        return 0


if __name__ == "__main__":
    sys.exit(run())
