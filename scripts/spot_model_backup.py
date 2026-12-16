"""Local two-disk archive of the completed, offline SMAT research bundles.

No trading, database, token or account access. Paths below are allowlists, not
a recursive copy of artifacts. The currently running desk is never a restore target.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from scripts import spot_model_store as store
from scripts.weekly_learning_store import Journal

require = store.require
A = Path("artifacts")
PRIMARY = A / "spot-model-vault-v1"
BACKUP = Path("F:/SmartMoneyAITrader_Backup/spot-model-vault-v1")
RUN = A / "dec14-lineage-v1"
BASELINE = "a2e5f538ea0f2d1d077c237146f9cbab04c0693a6283318cc5b4db5af717a959"
SHADOW = A / "dec14-shadow-tcn-v1"
AMP = A / "dec14-amplitude-v2"
PREVIOUS = [A / f"dec14-{x}-v1" for x in ("netprofit", "filter", "consensus", "regime", "flow")]
PUBLIC = re.compile(r"[A-Z0-9]{2,18}USDT-(1m|1h|5m|1d|fundingRate)-20\d\d-\d\d(?:-\d\d)?\.zip(?:\.CHECKSUM)?")
RECORDS = (
    "protocol.json",
    "model.json",
    "result.json",
    "plan.json",
    "results.json",
    "models.json",
    "primary.model.json",
    "transfer.model.json",
    "receipt.json",
    "sealed.json",
    "archives.json",
    "inventory.json",
    "finished.json",
    "comparison.md",
    "predictions.npz",
    "cashflows.jsonl",
    "normalization.npz",
    "norm.npz",
    "frozen.json",
    "reproduced.json",
    "holdout.json",
    "report.json",
    "score.json",
    "price_vectors.npz",
    "clarification.json",
    "observations.npz",
    "before.json",
    "training.json",
    "monthly.json",
    "daily.json",
    "diagnosis.json",
    "manifest.json",
    "vectors.npz",
    "uncertainty.json",
    "SOURCES.md",
    "candidates.npz",
    "candidates.json",
    "supplement-protocol.json",
    "supplement.json",
    "evaluation-locked.json",
    "adapt.npz",
    "calibration.npz",
    "macro.npz",
    "hashes.json",
)


def read(path):
    return json.loads(store.safe_path(path).read_bytes())


def put(files, path):
    path = Path(path)
    require(
        not path.is_absolute() and path.is_file() and store.safe_path(path).is_relative_to(Path.cwd()),
        "file outside project " + path.name,
    )
    files[store.relative(path.as_posix())] = path


def take(files, path, names=RECORDS):
    for item in names:
        p = path / item
        if p.is_file():
            put(files, p)


def pinned():
    path = RUN / "before.json"
    require(store.digest(path) == BASELINE, "changed baseline manifest")
    b = read(path)
    for field in ("files", "prior_files"):
        for name, h in b[field].items():
            require(store.digest(store.safe_path(name)) == h, "previous inputs changed " + Path(name).name)
    for job, h in b["ongoing"].items():
        require(store.digest(AMP / job / "run.json") == h, "observer changed")
    return b


def weekly(root, files):
    first = next(iter(sorted((root / "events").glob("*.json"))), None)
    require(first is not None, "empty weekly history")
    log = Journal(root, read(first)["protocol"])
    verified = sum(1 for _ in log.verified())
    require(
        verified == len(log.versions) == len(list((root / "packs").glob("*.json"))),
        "unmapped weekly versions",
    )
    for p in list((root / "events").glob("*.json")) + list((root / "packs").glob("*.json")):
        put(files, p)
    for p in root.glob("assessment-*.json"):
        checksum = p.with_suffix(".sha256")
        require(
            p.stem == "assessment-" + log.latest and store.digest(p) == checksum.read_text("ascii").strip(),
            "weekly assessment changed",
        )
        put(files, checksum)
        put(files, p)
    return {"head": log.head, "packs": verified, "events": log.count}


def matched(folder, files):
    f = folder / "model.json"
    obj = read(f)
    put(files, f)
    entries = []
    if "members" in obj:
        groups = obj["members"]
        if isinstance(groups, list):
            groups = {"": groups}
        for k, rows in groups.items():
            entries.extend((folder / k, r) for r in rows)
    elif "candidate" in obj:
        for k in ("candidate", "historical"):
            entries.extend((folder, r) for r in obj[k]["members"])
    else:
        raise ValueError("unknown model format")
    names = set()
    for parent, r in entries:
        filename = r.get("file", str(r["seed"]) + ".npz")
        require(re.fullmatch(r"[a-z0-9-]+\.npz", filename), "unexpected weight name")
        path = parent / filename
        require(
            path not in names and store.digest(store.safe_path(path)) == r["sha256"], "unverified weights"
        )
        names.add(path)
        put(files, path)
    if "norm" in obj:
        require(store.digest(folder / "norm.npz") == obj["norm"], "incorrect normalization")
        put(files, folder / "norm.npz")
    require(names, "no loaded members")
    return len(names)


def groups():
    base = pinned()
    versions = {}

    def add(tag, files, **fields):
        require(tag not in versions and files, "empty or duplicate version")
        versions[tag] = (files, {"baseline": base["head"], "promotion": False, "live": False, **fields})

    files = {}
    for f in Path("scripts").glob("*.py"):
        if f.name.startswith(("spot_", "weekly_")) or f.name == "__init__.py":
            put(files, f)
    for f in Path("tests").glob("test_*.py"):
        if f.name.startswith(("test_spot_", "test_weekly_")):
            put(files, f)
    for f in Path("docs").glob("*.md"):
        if f.name.startswith(("SPOT_", "WEEKLY_")):
            put(files, f)
    # Offline inference imports several older research and ledger helpers. The
    # closure is deliberately explicit, never a recursive copy of the project.
    for module in (
        "events/__init__",
        "events/store",
        "execution/__init__",
        "execution/broker",
        "execution/order_state",
        "risk/__init__",
        "risk/limits",
        "strategy/__init__",
        "strategy/ensemble",
        "scripts/audit_staged_weekly",
        "scripts/audit_weekly_forward",
        "scripts/audit_weekly_spot",
        "scripts/benchmark_weekly_learning",
        "scripts/check_weekly_retrain_value",
        "scripts/fetch_dated_basis_archives",
        "scripts/fetch_staged_candles",
        "scripts/fetch_weekly_pilot",
        "scripts/fetch_weekly_spot",
        "scripts/observe_weekly_spot",
        "scripts/research_daily_paper",
        "scripts/research_meme_modes",
        "scripts/research_weekly_spot",
        "scripts/research_weekly_staged",
        "scripts/verify_weekly_budget",
    ):
        put(files, Path(module + ".py"))
    for f in (
        "requirements.txt",
        "requirements-weekly-gpu-win.txt",
        "requirements-research.txt",
        "requirements-spot-demo.txt",
        "pyproject.toml",
    ):
        if Path(f).is_file():
            put(files, Path(f))
    put(files, RUN / "before.json")
    add("source-dec14", files)
    for name in ("forest", "payoff", "rank-dev", "risk-budget", "scale"):
        files = {}
        take(files, A / ("dec12-weekly-" + name))
        add("weekly-" + name, files)
    learn = A / "dec12-weekly-learning"
    for name in ("versions", "reference-cpu"):
        files = {}
        if name == "versions":
            take(files, learn)
        meta = weekly(learn / name, files)
        add("weekly-" + name, files, **meta)
    files = {}
    # Learner-only, locked historical subset. No changing status, UI, account,
    # credentials, current quotes, database, session or logs are in this set.
    for filename in base["prior_files"]:
        path = Path(filename)
        rel = path.relative_to(A / "spot-demo-v1/learner")
        require(
            re.fullmatch(
                r"(?:forecasts/\d{4}-\d{2}-\d{2}_[a-f0-9]{64}|feedback/\d{4}-\d{2}-\d{2}|weekly/(?:packs/[a-f0-9]{64}|events/\d{8}-[a-f0-9]{64}))\.json",
                rel.as_posix(),
            ),
            "not a frozen learner file",
        )
        put(files, path)
    add("weekly-observer-prefix", files, packs=sum("/packs/" in k for k in files))
    files = {}
    total = 0
    for rel in (
        "candidate",
        "reviewed",
        "gpu2/ensemble",
        "gpu2/repeat01",
        "gpu2/four_hour/six",
        "gpu2/four_hour/repeat01",
    ):
        total += matched(SHADOW / rel, files)
        take(files, SHADOW / rel)
    for rel in (
        ".",
        "baseline",
        "tail",
        "tail/frozen",
        "tail/equal",
        "tail/timing",
        "gpu2",
        "gpu2/four_hour",
    ):
        take(files, SHADOW / rel)
    tail = SHADOW / "tail/frozen"
    for row in read(tail / "model.json")["gpu"]["members"]:
        p = tail / f"member-{row['seed']}.npz"
        require(store.digest(p) == row["sha256"], "tail hash")
        total += 1
        put(files, p)
    for p in (SHADOW / "baseline").glob("*.py"):
        put(files, p)
    add("shadow-tcn", files, verified_members=total)
    files = {}
    count = sum(matched(AMP / "model" / group, files) for group in ("nine", "repeat-nine"))
    for rel in (".", "model", "history-confirmed", "model/first-source"):
        take(files, AMP / rel)
    for root in (AMP / "model/first-source/scripts", AMP / "before/scripts"):
        for f in root.glob("spot_*.py"):
            put(files, f)
    add("amplitude-v2", files, verified_members=count)
    for root in PREVIOUS:
        files = {}
        for rel in (".", "primary", "recent", "holdout", "replay125", "datasets"):
            take(files, root / rel)
        folders = [root / "models"]
        if root == PREVIOUS[0]:
            folders = [root / "models" / x for x in ("fit", "legacy-refit", "recent_fit")]
        count = sum(matched(folder, files) for folder in folders)
        if (root / "finished.json").exists():
            meta = read(root / "finished.json")
            for key, path in [
                ("model", root / "models/model.json"),
                ("comparison", root / "comparison.md"),
                ("result", root / "holdout/result.json"),
            ]:
                if key in meta and isinstance(meta[key], str):
                    require(store.digest(path) == meta[key], "bad " + key)
        add(root.name, files, verified_members=count)
    files = {}
    for path in [
        SHADOW / "stage",
        SHADOW / "gpu2/train_input",
        SHADOW / "gpu2/four_hour/inputs",
        PREVIOUS[0] / "early-inputs",
        *(r / "inputs" for r in PREVIOUS),
    ]:
        take(files, path)
        for f in path.glob("20??-??.np*"):
            if f.suffix in (".npz", ".npy"):
                put(files, f)
    add("training-matrices", files)
    files = {}
    public = [
        root / "public"
        for root in [
            SHADOW / "gpu2",
            SHADOW / "gpu2/four_hour",
            SHADOW / "tail",
            SHADOW / "tail/equal",
            SHADOW / "tail/timing",
            AMP,
            *PREVIOUS,
        ]
    ]
    for path in [*public, PREVIOUS[0] / "daily"]:
        for f in path.glob("*.zip"):
            if not PUBLIC.fullmatch(f.name):
                continue
            checksum = f.with_suffix(".zip.CHECKSUM")
            require(
                checksum.is_file()
                and store.digest(f) == checksum.read_text(encoding="ascii").split()[0].lower(),
                "archive checksum missing or incorrect: " + f.name,
            )
            put(files, f)
            put(files, checksum)
    add("public-inputs", files)
    return versions


def open_pair(create=False):
    require(
        Path.cwd().drive.upper() == "E:" and BACKUP.drive.upper() == "F:" and Path("F:/").is_dir(),
        "expected E and F disks",
    )
    return store.Vault(PRIMARY, create=create), store.Vault(BACKUP, create=create)


def publish_all(versions):
    left, right = open_pair(create=True)
    plan = {}
    with store.exclusive(left.root / "locks" / "preserve.lock"):
        for tag, (files, meta) in versions.items():
            version = left.publish(tag, files, meta)
            left.replicate(version, right)
            require(left.verify(version) == right.verify(version), "backup diverged")
            plan[tag] = {
                "version": version,
                "files": len(files),
                "bytes": sum(p.stat().st_size for p in files.values()),
                **meta,
            }
            print("verified", tag, len(files), version[:12], flush=True)
        pinned()
        for disk in (left, right):
            store.publish_file(
                disk.root / "releases" / ("baseline-" + store.sha(store.encode(plan)) + ".json"),
                data=store.encode(plan),
            )
            src = Path(store.__file__)
            store.publish_file(
                disk.root / "tools" / ("restore-" + store.digest(src)[:12] + ".py"),
                source=src,
                expected=store.digest(src),
            )
        store.publish_file(
            RUN / "reports" / ("baseline-" + store.sha(store.encode(plan)) + ".json"), data=store.encode(plan)
        )
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inventory", "backup"])
    args = parser.parse_args()
    versions = groups()
    keys = {k for files, _ in versions.values() for k in files}
    require(len(keys) == sum(len(files) for files, _ in versions.values()), "duplicate path in bundle")
    total = sum(Path(k).stat().st_size for k in keys)
    print("bytes", total, "files", len(keys), "groups", len(versions), flush=True)
    for name, (files, info) in versions.items():
        print(name, len(files), info.get("verified_members", info.get("packs", 0)), flush=True)
    if args.action == "backup":
        for drive in ("E:/", "F:/"):
            require(shutil.disk_usage(drive).free > total + 4 * 1024**3, "disk reserve")
        publish_all(versions)


if __name__ == "__main__":
    main()
