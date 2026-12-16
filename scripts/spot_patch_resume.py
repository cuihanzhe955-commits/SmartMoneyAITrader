"""Offline recovery exercise on scratch copies, never writing a production snapshot."""

import tempfile
from pathlib import Path

import numpy as np

from scripts import spot_model_checkpoint as cp
from scripts import spot_model_store as store
from scripts import spot_patch_archives as a
from scripts import spot_patch_model as model
from scripts import spot_patch_train as train
from scripts import spot_patch_verify as verify

check = store.require


def snapshot(folder, step, identity):
    paths = list(folder.glob(f"{step:08d}-*.npz"))
    check(len(paths) == 1, "ambiguous step")
    source = store.safe_path(paths[0])
    match = cp.FILENAME.fullmatch(source.name)
    raw = source.read_bytes()
    check(match and store.sha(raw) == match[2], "damaged recovery copy")
    return source, cp.decode(raw, identity, step)


def same_state(actual, expected):
    step, metrics, arr = actual
    j, snapshot, original = expected
    check(step == j and metrics == snapshot and arr.keys() == original.keys(), "recovery cursor changed")
    for k, v in arr.items():
        check(
            v.dtype == original[k].dtype
            and v.shape == original[k].shape
            and v.tobytes() == original[k].tobytes(),
            "resumption divergence: " + k,
        )
    return len(arr)


def run():
    p = a.plan()
    spec = train.validated()
    raw, supervised, target, _, _, info = train.data.matrix(p)
    check(info == spec["data"], "training matrix changed")
    torch, room = train.tr.prepare_cuda()
    primary, replica = train.bk.open_pair()
    # Deliberately omit the last snapshot. Resume from the replica only.
    results = {}
    with tempfile.TemporaryDirectory(prefix="restore-probe-") as directory:
        root = Path(directory)
        check(
            root.parent == Path(tempfile.gettempdir()) and root.drive and root.drive.lower() != "c:",
            "isolated non-system scratch required",
        )
        stores = tuple(store.Vault(root / k, create=True) for k in ("first", "second"))
        seed = p["seeds"][0]
        pair = [e for e in spec["members"] if e["seed"] == seed and e["arm"] in ("pre", "ssl")]
        check([e["arm"] for e in pair] == ["pre", "ssl"], "missing seed pair")
        with np.load(train.OUT / pair[0]["file"], allow_pickle=False) as f:
            encoder = {k: f[k] for k in f.files if not k.startswith("head.")}
        for e in pair:
            pre = e["arm"] == "pre"
            key = "pre" if pre else "fine"
            job = e["job"]
            source = replica.root / "checkpoints" / job
            ref = primary.root / "checkpoints" / job
            ident = store.safe_path(source / "identity.json")
            check(store.digest(ident) == e["identity"], "wrong identity")
            config = a.fa.read(ident)["identity"]
            inputs = config["inputs"]
            check(
                inputs["data"] == info["sha256"]
                and inputs["trainer"] == store.digest(train.__file__)
                and inputs["protocol"] == a.LOCK
                and inputs["role"] == e["arm"]
                and inputs["encoder"] == e["parent"]
                and all(store.digest(Path("scripts") / n) == h for n, h in inputs["code"].items()),
                "unbound source",
            )
            start, finish = verify.expected_steps(p, info, pre)[-2:]
            checkpoint, _ = snapshot(source, start, e["identity"])
            dest = stores[1].root / "checkpoints" / job
            for file in (ident, checkpoint):
                store.publish_file(dest / file.name, source=file, expected=store.digest(file))
            x = torch.as_tensor(raw if pre else supervised, device="cuda")
            y = x if pre else torch.as_tensor(target, device="cuda")

            def factory(module, is_pre=pre):
                return model.network(module, pre=is_pre, encoder=None if is_pre else encoder)

            net, r = train.training.fit(
                torch,
                room,
                stores,
                job,
                inputs,
                factory,
                model.pre_loss if pre else model.loss,
                x,
                y,
                seed=seed,
                epochs=p[key + "_epochs"],
                batch=p["batch"],
                group=8,
                lr=p[key + "_lr"],
                every=p["save_every"],
            )
            check(
                r["resume_step"] == start
                and r["last_step"] == finish
                and r["updates_this_run"] == finish - start
                and r["recovery"]["copies"] == ["backup"]
                and r["identity"] == e["identity"],
                "wrong recovery step",
            )
            _, original = snapshot(ref, finish, e["identity"])
            count = 0
            for disk in stores:
                _, resumed = snapshot(disk.root / "checkpoints" / job, finish, e["identity"])
                count = same_state(resumed, original)
            results[e["arm"]] = {
                "job": job,
                "from_backup": start,
                "finished": finish,
                "updates": r["updates_this_run"],
                "matching_tensors": count,
                "exact": True,
            }
            print(results[e["arm"]], flush=True)
            del net, x, y
    check(not root.exists(), "scratch cleanup failed")
    store.publish_file(
        a.ROOT / "reports/resume-probe.json",
        data=store.encode(
            {"runs": results, "scratch_removed": True, "model": store.digest(train.OUT / "model.json")}
        ),
    )


if __name__ == "__main__":
    run()
