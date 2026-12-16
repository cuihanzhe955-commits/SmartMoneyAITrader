"""Finite continuation of a named, local research run. No scheduler, daemon or restart loop."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_train_scratch as scratch

ROOT = Path("artifacts/dec16-clock-router-v1")
ORIGINAL = Path("artifacts/dec16-tide-v1")
PACED = Path("artifacts/dec16_paced_v1")
PRIOR_RUN = ORIGINAL / "runs/20261216T031431-5812"
FILES = (
    "scripts/spot_clock_job.py",
    "scripts/spot_clock_report.py",
    "scripts/spot_clock_router.py",
    "tests/test_spot_clock_router.py",
    "tests/test_spot_clock_job.py",
)
check = store.require


def now():
    return datetime.now(UTC).isoformat()


def read(path):
    return json.loads(store.safe_path(path).read_bytes())


def fingerprints():
    return {k: store.digest(store.safe_path(k)) for k in FILES}


def contract():
    return {
        "source": fingerprints(),
        "base": store.digest(ORIGINAL / "protocol.json"),
        "paced": store.digest(PACED / "protocol.json"),
        "checks": [
            store.digest(where / "test-proof.json") for where in (ORIGINAL, PACED, ROOT)
        ],
        "research_only": True,
        "promotion": False,
        "execution": "none",
        "history": "28 days inclusive, UTC 04/16, 721-minute outcomes observed, minimum 14",
        "selection": "Prefer incumbent unless challenger strictly wins >=2 of mean gross market direction, per-asset base net sign and gross MAE. No P&L threshold fitting.",
        "panel": "Same 14 monthly control windows. Supplemental day excluded. This is not a second holdout.",
    }


def verify(p):
    check(
        {k: v for k, v in p.items() if k != "frozen"} == contract(),
        "study binding changed",
    )
    for path in (ROOT, PACED, ORIGINAL):
        qa = read(path / "test-proof.json")
        check(
            qa["rc"] == 0 and qa["cleaned"] and qa["stable"] and not qa["network"],
            "offline proof",
        )
    check(
        read(ROOT / "test-proof.json")["code"] == fingerprints(),
        "untested analysis code",
    )


def freeze():
    check(not (ROOT / "protocol.json").exists(), "already frozen")
    for root in (ORIGINAL, PACED):
        check(
            not any(
                (root / item).exists()
                for item in (
                    "public",
                    "before.json",
                    "forecasts.npz",
                    "result.json",
                    "archives.json",
                    "daily-klines",
                    "sealed.json",
                )
            ),
            "holdout already visible",
        )
    p = {**contract(), "frozen": now()}
    verify(p)
    store.publish_file(ROOT / "protocol.json", data=store.encode(p))
    print("frozen", store.digest(ROOT / "protocol.json"), flush=True)


def wait_file(path, limit, *, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + limit
    while not path.is_file():
        left = deadline - clock()
        if left <= 0:
            raise TimeoutError("incomplete stage " + path.name)
        sleep(min(5, left))
    return read(path)


def _retry():
    from artifacts.dec16_paced_v1 import run as training

    return training.run()


def first_status():
    # Only observe files from the named run. A failed or orphaned parent never
    # counts as a free GPU unless we can verify its closed log and exit record.
    record = wait_file(PRIOR_RUN / "train-end.json", 5400)
    if record["exit_code"] != 0:
        from scripts import spot_paced_snapshot as snap

        snap.ready()
        snap.verify()
        # The last record is published just before the controller releases its lock.
        for attempt in range(15):
            try:
                with store.exclusive(ORIGINAL / "pipeline.lock"):
                    snap.ready()
                    break
            except OSError:
                if attempt == 14:
                    raise
                time.sleep(1)
        print(now(), "upstream thermal timeout verified; isolated retry", flush=True)
        rc = _retry()
        return "paced", rc
    print(now(), "original training completed; no retry", flush=True)
    for phase in ("fetch-history", "score", "verify", "fetch-day", "verify-day"):
        record = wait_file(PRIOR_RUN / (phase + "-end.json"), 2700)
        if record["exit_code"] != 0:
            return "original", record["exit_code"]
    return "original", 0


def worker():
    from artifacts.dec16_paced_v1 import fit
    from scripts import spot_paced_snapshot as snap

    check(
        snap.verify() and read(PACED / "test-proof.json")["code"] == fit.code(),
        "stale retry",
    )
    verify(read(ROOT / "protocol.json"))
    print(now(), "waiting on original run", PRIOR_RUN.name, flush=True)
    which, rc = first_status()
    dataset = PACED if which == "paced" else ORIGINAL
    print(now(), "upstream exit", which, rc, flush=True)
    if (dataset / "research-receipt.json").is_file():
        from scripts import spot_clock_report as report

        report.assess(which)
    check(
        rc == 0
        and (dataset / "day-receipt.json").is_file()
        and (ROOT / "verified.json").is_file(),
        "incomplete run; retain original stage logs",
    )
    return 0


def start():
    check(
        len(sys.argv) == 1
        and sys.platform == "win32"
        and Path(__file__).resolve().parents[1] == Path.cwd().resolve(),
        "only launch from this Windows checkout",
    )
    with store.exclusive(ROOT / "continuation.lock"):
        verify(read(ROOT / "protocol.json"))
        check(not (ROOT / "verified.json").exists(), "already assessed")
        out = (
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        store.safe_path(out).mkdir(parents=True, exist_ok=False)
        code = (
            "import sys; from scripts.spot_train_scratch import _worker,_offline; "
            "_worker(False);sys.addaudithook(_offline);"
            "from scripts.spot_clock_job import worker;sys.exit(worker())"
        )
        with (
            scratch.scratch() as temp,
            (out / "worker.log").open("xb", buffering=0) as stream,
        ):
            proc = subprocess.Popen(
                [sys.executable, "-s", "-B", "-X", "utf8", "-u", "-c", code],
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=scratch.environment(temp),
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            meta = {
                "start": now(),
                "worker": proc.pid,
                "controller": os.getpid(),
                "scratch": temp.drive,
                "parent": PRIOR_RUN.name,
                "execution": "none",
                "promotion": False,
            }
            try:
                store.publish_file(out / "start.json", data=store.encode(meta))
                print(meta, flush=True)
            finally:
                rc = proc.wait()
        meta.update(
            exit_code=rc,
            end=now(),
            cleaned=not temp.exists(),
            log=store.digest(out / "worker.log"),
        )
        store.publish_file(out / "end.json", data=store.encode(meta))
        return rc or int(temp.exists())


if __name__ == "__main__":
    sys.exit(start())
