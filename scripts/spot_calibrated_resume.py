"""Recover both stages in a private temporary vault; never write to the original checkpoints."""

import tempfile
from pathlib import Path

from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as model
from scripts import spot_calibrated_train as trainer
from scripts import spot_model_store as store
from scripts import spot_patch_model as patch
from scripts import spot_patch_resume as recovery
from scripts import spot_patch_verify as prior

check = store.require


def exercise(torch, room, stores, replica, ref, p, entry, initial, rows, spec):
    phase = entry["role"]
    job = entry["job"]
    check(job == f"cal15-{cfg.LOCK[:10]}-{phase}-{entry['seed']}", "wrong job")
    source = replica.root / "checkpoints" / job
    ident = store.safe_path(source / "identity.json")
    check(store.digest(ident) == entry["identity"], "identity mismatch")
    config = cfg.old.fa.read(ident)["identity"]
    inputs = config["inputs"]
    check(
        inputs
        == {
            "role": phase,
            "data": spec["data"]["sha256"],
            "source": spec["source"],
            "protocol": cfg.LOCK,
            "parent": entry["parent"],
            "files": spec["files"],
        },
        "training lineage",
    )
    pre = phase == "pre"
    start, finish = prior.expected_steps(p, spec["data"]["rows"], pre)[-2:]
    archived, (_, cursor, _) = recovery.snapshot(source, start, entry["identity"])
    check(cursor["next_batch"] > 0 and finish == entry["steps"], "resume needs a mid-epoch snapshot")
    folder = stores[1].root / "checkpoints" / job
    for f in (ident, archived):
        store.publish_file(folder / f.name, source=f, expected=store.digest(f))
    x = torch.as_tensor(rows["hourly" if pre else "supervised"], device="cuda")
    y = x if pre else torch.as_tensor(rows["labels"], device="cuda")
    _, r = trainer.training.fit(
        torch,
        room,
        stores,
        job,
        inputs,
        trainer.factory(phase, initial),
        patch.pre_loss if pre else model.loss,
        x,
        y,
        **trainer.configure(p, phase, entry["seed"]),
    )
    check(
        r["resume_step"] == start
        and r["updates_this_run"] == finish - start
        and r["last_step"] == finish
        and r["recovery"]["copies"] == ["backup"]
        and r["identity"] == entry["identity"],
        "wrong restore source",
    )
    _, expected = recovery.snapshot(ref.root / "checkpoints" / job, finish, entry["identity"])
    for vault in stores:
        _, actual = recovery.snapshot(vault.root / "checkpoints" / job, finish, entry["identity"])
        count = recovery.same_state(actual, expected)
    return {
        "job": job,
        "from_backup": start,
        "finished": finish,
        "updates": finish - start,
        "matching_tensors": count,
        "exact": True,
    }


def run():
    p = cfg.plan()
    spec = trainer.validated()
    rows, info = cfg.matrix(p)
    check(info == spec["data"], "matrix drift")
    torch, room = trainer.tr.prepare_cuda()
    primary, replica = trainer.bk.open_pair()
    seed = p["seeds"][0]
    initial, parent = trainer.initial_params(p["paired_pre"][0])
    results = {}
    with tempfile.TemporaryDirectory(prefix="cal15-restore-") as directory:
        root = Path(directory)
        check(
            root.parent == Path(tempfile.gettempdir()) and root.drive and root.drive.lower() != "c:",
            "scratch drift",
        )
        stores = tuple(store.Vault(root / k, create=True) for k in ("primary", "replica"))
        for entry in spec["members"][:2]:
            check(entry["parent"] == parent and seed == entry["seed"], "seed mismatch")
            report = exercise(torch, room, stores, replica, primary, p, entry, initial, rows, spec)
            print(report, flush=True)
            results[entry["role"]] = report
            parent = entry["sha256"]
            initial = trainer.read_weights(trainer.OUT / entry["file"], parent)
    check(list(results) == list(trainer.ACTIONS) and not root.exists(), "incomplete restoration")
    store.publish_file(
        cfg.ROOT / "reports/restore-probe.json",
        data=store.encode(
            {
                "model": store.digest(trainer.OUT / "model.json"),
                "recovery": results,
                "original_touched": False,
            }
        ),
    )


if __name__ == "__main__":
    run()
