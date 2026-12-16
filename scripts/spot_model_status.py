"""Read-only comparison of offline version receipts, minibatch snapshots and exports."""

from __future__ import annotations

import argparse
import json

import numpy as np

from scripts import spot_model_backup as bk
from scripts import spot_model_checkpoint as cp
from scripts import spot_model_store as store

require = store.require


def checkpoint_chain(vault, member):
    job = member["job"]
    require(store.FAMILY.fullmatch(job), "invalid training member")
    store.relative(job + "/identity.json")
    folder = store.safe_path(vault.root / "checkpoints" / job)
    doc = store.safe_path(folder / "identity.json")
    require(store.digest(doc) == member["identity"], "checkpoint fingerprint changed")
    identity = bk.read(doc)
    require(identity["job"] == job and identity["schema"] == 1, "incorrect job")
    cfg = identity["identity"]
    require(
        cfg["seed"] == member["seed"] and cfg["inputs"]["seed_source"] == member["parent"], "lineage mismatch"
    )
    steps = (cfg["rows"] + cfg["batch"] - 1) // cfg["batch"]
    require(member["steps"] == steps * cfg["epochs"], "incomplete training")
    snapshots = {}
    final = None
    for f in sorted(folder.glob("*.npz")):
        m = cp.FILENAME.fullmatch(f.name)
        require(m and 0 < int(m[1]) <= member["steps"] and int(m[1]) not in snapshots, "unexpected step")
        step = int(m[1])
        require(store.safe_path(f).stat().st_size <= cp.MAX_BYTES, "oversized checkpoint")
        raw = f.read_bytes()
        require(store.sha(raw) == m[2], "damaged checkpoint")
        _, progress, tensors = cp.decode(raw, member["identity"], step)
        require(
            (progress["epoch"], progress["next_batch"]) == divmod(step, steps)
            and progress["curve"] == member["curve"][: step // steps],
            "incorrect cursor or history",
        )
        for i in range(len(cfg["parameter_order"])):
            require(float(tensors[f"opt.{i}.step"].item()) == step, "optimizer does not match cursor")
        require(
            all(tensors[k].dtype == np.uint8 and tensors[k].size for k in ("rng.cpu", "rng.cuda")),
            "missing RNG",
        )
        snapshots[step] = m[2]
        final = tensors
    require(bool(snapshots) and max(snapshots) == member["steps"], "missing final checkpoint")
    return snapshots, final


def validate_pair(vaults, member, weights, every):
    first, state = checkpoint_chain(vaults[0], member)
    second, _ = checkpoint_chain(vaults[1], member)
    require(first == second, "checkpoint copies differ")
    require(every >= 1 and max(np.diff([0, *sorted(first)])) <= every, "checkpoint gap")
    require(set(weights) == {k[6:] for k in state if k.startswith("model.")}, "incomplete export")
    for k, w in weights.items():
        a = state["model." + k]
        require(a.dtype == w.dtype and np.array_equal(a, w), "export does not match the last update")
    return len(first)


def audit(receipt, deep=False):
    vaults = bk.open_pair()
    a, b = vaults
    versions = a.release(receipt)
    require(versions == b.release(receipt), "inconsistent release receipts")
    catalog = {}
    for vid in versions:
        first = a.verify(vid) if deep else a.manifest(vid)
        second = b.verify(vid) if deep else b.manifest(vid)
        require(first == second and not catalog.keys() & first["files"].keys(), "manifest conflict")
        catalog.update(first["files"])
    store.valid_names(catalog)
    prefix = "artifacts/dec14-edge-v1/"

    def source(name):
        rec = catalog[prefix + name]
        for v in vaults:
            require(store.digest(v.blob(rec["sha256"])) == rec["sha256"], "model digest mismatch")
        return a.blob(rec["sha256"])

    counts = []
    if prefix + "models/model.json" in catalog:
        spec = bk.read(source("models/model.json"))
        cfg = bk.read(source("protocol.json"))
        require([r["seed"] for r in spec["members"]] == cfg["seeds"], "seed mismatch")
        for r in spec["members"]:
            path = source("models/" + r["file"])
            require(path.name == r["sha256"], "unexpected exported weight")
            with np.load(path, allow_pickle=False) as obj:
                counts.append(validate_pair(vaults, r, dict(obj), cfg["every"]))
    return {
        "receipt": receipt,
        "full_object_scan": deep,
        "groups": len(versions),
        "files": len(catalog),
        "members_checked": len(counts),
        "checkpoint_pairs": sum(counts),
        "live": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只核验本机离线训练归档，绝不启用交易")
    parser.add_argument("--release", required=True, help="完整的 baseline-...json 清单名")
    parser.add_argument("--deep", action="store_true", help="复核两盘每个对象，耗时较长")
    args = parser.parse_args()
    print(json.dumps(audit(args.release, args.deep), sort_keys=True))
