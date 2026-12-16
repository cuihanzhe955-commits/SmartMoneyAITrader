"""Run one sealed research job, with transport permitted only for public historical files."""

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
ROOT = Path("artifacts/dec16-quality-v1")
PYTHON = PROJECT / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
STAGES = (
    ("train", "fit", "run()", "replicas.json"),
    ("monthly-history", "run", "fetch()", "archives.json"),
    ("monthly-verification", "report", "save()", "verified.json"),
)


def stamp():
    return datetime.now(UTC).isoformat()


def interrupted(error):
    # Never retry a server refusing a file, a cert failure, a schema error or a checksum failure.
    if not str(error).startswith("spread archive unavailable at "):
        return False
    reason = error.__cause__
    return isinstance(reason, (OSError, http.client.IncompleteRead)) and not isinstance(
        reason, ssl.SSLCertVerificationError
    )


def fetch():
    from scripts import spot_quality_fit as fit

    p, _ = fit.validated()
    store.require(
        fit.read(ROOT / "replicas.json")["model"]
        == store.digest(fit.OUT / "model.json"),
        "unreplicated model",
    )
    # Every retry resumes pinned files inside fetch(), without changing the sample.
    pauses = (10, 30, 60, 120, 180)
    for attempt in range(len(pauses) + 1):
        try:
            fit.archives.fetch(p)
            print("verified sealed monthly panel", flush=True)
            return
        except ValueError as error:
            if attempt == len(pauses) or not interrupted(error):
                raise
            print(
                "transport interrupted",
                type(error.__cause__).__name__,
                "resume in",
                pauses[attempt],
                flush=True,
            )
            time.sleep(pauses[attempt])


def command(name, module, action):
    store.require(
        (name, module, action) in {z[:3] for z in STAGES}, "undeclared research task"
    )
    code = "import sys;from scripts.spot_train_scratch import _worker,_offline;_worker(False);"
    if not name.endswith("-history"):
        code += "sys.addaudithook(_offline);"
    return code + f"from scripts import spot_quality_{module} as study;study.{action}"


def execute(folder, stage):
    name, module, action, done = stage
    logfile = folder / (name + ".log")
    start = time.monotonic()
    with scratch.scratch() as tmp, logfile.open("xb", buffering=0) as stream:
        env = scratch.environment(tmp)
        env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4")
        child = subprocess.Popen(
            [
                str(PYTHON),
                "-s",
                "-B",
                "-X",
                "utf8",
                "-u",
                "-c",
                command(name, module, action),
            ],
            cwd=PROJECT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW
            | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
        )
        info = {
            "stage": name,
            "started": stamp(),
            "controller": os.getpid(),
            "worker": child.pid,
            "network": name.endswith("-history"),
            "drive": tmp.drive,
            "execution": "none",
            "promotion": False,
        }
        try:
            store.publish_file(folder / (name + "-start.json"), data=store.encode(info))
            print(name, info["started"], child.pid, flush=True)
        finally:
            rc = child.wait()
    info.update(
        finished=stamp(),
        elapsed_seconds=round(time.monotonic() - start, 2),
        exit_code=rc,
        scratch_removed=not tmp.exists(),
        log_sha256=store.digest(logfile),
    )
    store.publish_file(folder / (name + "-end.json"), data=store.encode(info))
    print(name, "exit", rc, info["elapsed_seconds"], flush=True)
    if rc != 0 or tmp.exists() or not store.safe_path(ROOT / done).is_file():
        return rc or 1
    return 0


def run():
    store.require(
        sys.platform == "win32"
        and Path.cwd().resolve() == PROJECT
        and len(sys.argv) == 1
        and PYTHON.is_file(),
        "only this Windows checkout",
    )
    with store.exclusive(ROOT / "pipeline.lock"):
        final = store.safe_path(ROOT / "verified.json")
        if final.is_file():
            print("already verified; refusing a second sample")
            return 0
        directory = (
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        store.safe_path(directory).mkdir(parents=True, exist_ok=False)
        for stage in STAGES:
            if store.safe_path(ROOT / stage[3]).is_file():
                continue
            rc = execute(directory, stage)
            if rc:
                return rc
        store.require(
            final.is_file() and (ROOT / "boundary.json").is_file(),
            "missing research receipts",
        )
        store.publish_file(
            directory / "complete.json",
            data=store.encode(
                {
                    "end": stamp(),
                    "primary": store.digest(ROOT / "verified.json"),
                    "boundary": store.digest(ROOT / "boundary.json"),
                    "execution": "none",
                    "promotion": False,
                }
            ),
        )
        return 0


if __name__ == "__main__":
    sys.exit(run())
