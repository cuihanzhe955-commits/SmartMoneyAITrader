"""Run one sealed research job, with transport permitted only for public historical files."""

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_stress_finish as proof
from scripts import spot_stress_readout as audit
from scripts import spot_train_scratch as scratch
from scripts.spot_quality_run import interrupted

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path("artifacts/dec16-focusnet-v1")
PYTHON = PROJECT / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
STAGES = (
    ("monthly-history", "run", "fetch()", "archives.json"),
    ("monthly-verification", "report", "save()", "verified.json"),
)


def stamp():
    return datetime.now(UTC).isoformat()


def fetch():
    from scripts import spot_focusnet_fit as fit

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
    return (
        code + f"from scripts import spot_focuscheck_{module} as study;study.{action}"
    )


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


PLAN = "be55cfb55e3cdd8e0b2069ee5aa672dcd88a3de06f042a779eba26a58c1cb0bb"
check = store.require
read = proof.read


def code():
    return {
        p.as_posix(): store.digest(store.safe_path(p))
        for pattern in (
            "scripts/spot_focuscheck_*.py",
            "tests/test_spot_focuscheck_*.py",
        )
        for p in sorted(Path(".").glob(pattern))
    }


def verify_design():
    p = read(ROOT / "protocol.json", PLAN)
    check(
        not any(p["permissions"].values())
        and p["costs"] == audit.COSTS
        and p["primary"] == "focusnet"
        and p["comparison"] == "conditional",
        "invalid training scope",
    )
    for name, h in p["code"].items():
        check(store.digest(Path(name)) == h, "training code drift")
    return p


def freeze(log, standin):
    p = verify_design()
    check(
        not any(
            (ROOT / k).exists()
            for k in ("public", "archives.json", "result.json", "verified.json")
        ),
        "price access before evaluation lock",
    )
    report = read(ROOT / "audit" / log)
    check(
        report["rc"] == 0
        and report["stable"]
        and report["cleaned"]
        and report["offline"]
        and report["code"] == code()
        and all(f in report["files"] for f in code() if f.startswith("tests/"))
        and report["log_hash"] == store.digest(ROOT / "audit" / report["log"]),
        "invalid tests",
    )
    history = (ROOT / "audit" / standin).read_text("utf8")
    check(
        history.count("substitution only, not fresh performance") == 4
        and "Traceback" not in history,
        "legacy baseline validation",
    )
    store.publish_file(ROOT / "review-proof.json", data=store.encode(report))
    store.publish_file(
        ROOT / "review-plan.json",
        data=store.encode(
            {
                "code": code(),
                "test": store.digest(ROOT / "review-proof.json"),
                "plan": PLAN,
                "registered": stamp(),
                "standin": store.digest(ROOT / "audit" / standin),
                "groups": p["groups"],
                "execution": "none",
                "promotion": False,
                "method": "No changes to training, holdout or exposure. Independent minute reconstruction across all six arms and paired errors on the conditional entries before removing the best entry week.",
            }
        ),
    )
    print("locked", store.digest(ROOT / "review-plan.json"))


def verify_review():
    p = verify_design()
    h = read(ROOT / "review-plan.json")
    check(
        h["code"] == code()
        and h["plan"] == PLAN
        and h["test"] == store.digest(ROOT / "review-proof.json")
        and h["groups"] == p["groups"]
        and h["execution"] == "none"
        and not h["promotion"],
        "review mismatch",
    )
    return p


def training():
    p = verify_review()
    receipts = list((ROOT / "runs").glob("*/trained.json"))
    check(len(receipts) == 1, "expected a unique completed trainer")
    trained = read(receipts[0])
    end = proof.check_stage(receipts[0].parent, "train")
    model = store.digest(ROOT / "models/model.json")
    check(
        trained["model"] == model
        and trained["replicas"] == store.digest(ROOT / "replicas.json")
        and read(ROOT / "sealed.json") == {"model": model, "protocol": PLAN}
        and read(ROOT / "replicas.json")["model"] == model
        and end["exit_code"] == 0,
        "invalid weights",
    )
    members = read(ROOT / "models/model.json")["members"]
    check([m["seed"] for m in members] == p["seeds"], "missing seed")
    device = audit.device_counts(members, epochs=p["epochs"], stride=p["save_every"])
    print("weights and update blocks verified", device, flush=True)
    return model


def run():
    check(
        sys.platform == "win32"
        and Path.cwd().resolve() == PROJECT
        and PYTHON.is_file()
        and len(sys.argv) == 1,
        "unexpected host",
    )
    verify_review()
    # No repeated polls or new scheduler. Either wait for the exact active job or use its sealed output.
    if not list((ROOT / "runs").glob("*/trained.json")):
        starts = list((ROOT / "runs").glob("*/train-start.json"))
        check(len(starts) == 1, "ambiguous trainer")
        info = read(starts[0])
        check(
            info["execution"] == "none" and not info["network"],
            "not an offline trainer",
        )
        if not (starts[0].parent / "trained.json").exists():
            proof.wait_for_exit(
                info["controller"], datetime.fromisoformat(info["started"]).timestamp()
            )
    with store.exclusive(ROOT / "pipeline.lock"):
        model = training()
        check(not (ROOT / "verified.json").exists(), "already evaluated")
        folder = (
            ROOT
            / "runs"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid()))
        )
        store.safe_path(folder).mkdir(parents=True, exist_ok=False)
        for stage in STAGES:
            verify_review()
            if (ROOT / stage[3]).is_file():
                continue
            rc = execute(folder, stage)
            if rc:
                return rc
            proof.check_stage(folder, stage[0])
        verify_review()
        verified = read(ROOT / "verified.json")
        check(
            verified["verified"]
            and verified["execution"] == "none"
            and not verified["promotion"]
            and verified["review_plan"] == store.digest(ROOT / "review-plan.json")
            and all(
                store.digest(ROOT / name) == verified[key]
                for name, key in (
                    ("result.json", "result"),
                    ("boundary.json", "boundary"),
                    ("comparison.json", "comparison"),
                    ("REPORT.md", "report"),
                )
            ),
            "incomplete evidence",
        )
        store.publish_file(
            folder / "complete.json",
            data=store.encode(
                {
                    "end": stamp(),
                    "primary": store.digest(ROOT / "verified.json"),
                    "model": model,
                    "execution": "none",
                    "promotion": False,
                }
            ),
        )
        print("six arms independently verified", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(run())
