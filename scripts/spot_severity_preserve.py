"""Append only this offline validation to the two independent research vaults."""

from pathlib import Path

from scripts import spot_model_backup as backup
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_severity_archives as archives
from scripts import spot_severity_fit as fit
from scripts import spot_tail_data as d

ROOT = fit.ROOT
check = store.require
FAMILY = "severity15-validation"


def files_for(p):
    include = [
        ROOT / name
        for name in (
            "verified.json",
            "incident-clock.json",
            "incident-recheck.json",
            "archives-cross.json",
            "archives-recent.json",
            "replicas.json",
            "REPORT.md",
            "monthly.csv",
        )
    ]
    include.extend(
        Path("scripts", f"spot_severity_{name}.py")
        for name in (
            "eval",
            "ledger",
            "assess",
            "verify",
            "finish",
            "report",
            "preserve",
        )
    )
    include.extend(
        Path("tests", f"test_spot_severity_{name}.py")
        for name in ("assess", "learning", "ledger", "gate")
    )
    for key in ("cross", "recent"):
        folder = ROOT / key
        include.extend(
            folder / name
            for name in ("result.json", "tickets.jsonl", "forecasts.npz", "before.json")
        )
        inventory = archives.inventory(p, key)
        for f, _ in inventory.values():
            if f.parent == store.safe_path(ROOT / "public"):
                include.extend(
                    [
                        f.relative_to(Path.cwd()),
                        archives.arch._sidecar(f).relative_to(Path.cwd()),
                    ]
                )
    histories = sorted((ROOT / "audit").glob("tests-*.json"))
    for path in histories:
        record = d.read(path)
        check(
            record["sha256"] == store.digest(path.with_suffix(".log"))
            and record["cleaned"]
            and not record["network"],
            "test record drift",
        )
        include.append(path)
    stages = set()
    for path in sorted((ROOT / "runs").glob("*/*-end.json")):
        record = d.read(path)
        phase = record["phase"]
        check(
            phase in ("train", "fetch", "score", "readback")
            and record["execution"] == "none"
            and record["log_sha256"] == store.digest(path.parent / (phase + ".log")),
            "runtime evidence drift",
        )
        if record["exit_code"] == 0 and record["scratch_removed"]:
            stages.add(phase)
        include.extend([path, path.parent / (phase + "-start.json")])
    check(len(stages) == 4, "some phases incomplete")
    tests = d.read(histories[-1])
    check(
        tests["rc"] == 0
        and len(tests["files"]) >= 64
        and all(store.digest(Path(k)) == v for k, v in tests["code"].items()),
        "latest regression missing",
    )
    check(len(include) == len(set(include)), "duplicate path")
    return sorted(include), tests["outcome"]


def main():
    p, spec = fit.validated()
    check(
        d.read(ROOT / "replicas.json")["model"] == store.digest(fit.OUT / "model.json"),
        "unbound copies",
    )
    summary = d.read(ROOT / "verified.json")
    check(
        not summary["promoted"]
        and not summary["live"]
        and summary["execution"] == "none"
        and all(
            r["reconciled"] and store.digest(ROOT / k / "result.json") == r["sha256"]
            for k, r in summary["panels"].items()
        ),
        "unconfirmed replay",
    )
    previous = d.read(ROOT / "replicas.json")["receipt"]
    paths, tests = files_for(p)
    dest = ROOT / "research-receipt.json"
    name = (
        d.read(dest)["receipt"]
        if dest.is_file()
        else fit.inputs_parent(previous, FAMILY, "severity15-weights", paths)
    )
    disks = backup.open_pair()
    a, b = disks
    books = [release.checked_release(disk, name) for disk in disks]
    check(
        books[0] == books[1] and a.root.drive != b.root.drive, "vault readback mismatch"
    )
    item = books[0][FAMILY]
    version = item["version"]
    check(
        item["previous_release"] == previous
        and a.verify(version) == b.verify(version)
        and set(a.manifest(version)["files"]) == {x.as_posix() for x in paths},
        "incomplete replication",
    )
    info = {
        "receipt": name,
        "previous": previous,
        "family": FAMILY,
        "version": version,
        "drives": [v.root.drive for v in disks],
        "verified": True,
        "new_files": len(paths),
        "bytes": item["bytes"],
        "execution": "none",
        "promoted": False,
        "profit_gate": summary["joint_pass"],
        "regression": tests,
        "model_members": len(spec["members"]),
        "report": store.digest(ROOT / "REPORT.md"),
    }
    store.publish_file(dest, data=store.encode(info))
    print(info, flush=True)


if __name__ == "__main__":
    main()
