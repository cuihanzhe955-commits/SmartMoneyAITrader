"""Validate both snapshot trees, transfer integrity and the offline replay ledger."""

import json
from pathlib import Path

import numpy as np

from scripts import spot_model_backup as bk
from scripts import spot_model_checkpoint as cp
from scripts import spot_model_release as rel
from scripts import spot_model_store as store
from scripts import spot_patch_archives as a
from scripts import spot_patch_eval as evaluate
from scripts import spot_patch_model as model
from scripts import spot_patch_train as train

check = store.require


def expected_steps(p, info, pre):
    count = info["hourly" if pre else "supervised"]
    n = (count + p["batch"] - 1) // p["batch"]
    epochs = p["pre_epochs" if pre else "fine_epochs"]
    offsets = [*range(p["save_every"], n, p["save_every"]), n]
    return [i * n + k for i in range(epochs) for k in offsets]


def snapshots(vaults, entry, steps, params):
    job = entry["job"]
    check(Path(job).name == job and job.startswith("patch24-"), "invalid job")
    folders = [v.root / "checkpoints" / job for v in vaults]
    check(
        all(store.digest(store.safe_path(f / "identity.json")) == entry["identity"] for f in folders),
        "unexpected run",
    )
    files = sorted(p.name for p in folders[0].glob("*.npz"))
    check(files == sorted(p.name for p in folders[1].glob("*.npz")), "unmirrored checkpoints")
    check(len(steps) == len(files) and entry["steps"] == steps[-1], "save interval")
    for name, step in zip(files, steps, strict=True):
        match = cp.FILENAME.fullmatch(name)
        check(match and int(match[1]) == step, "checkpoint name")
        primary, other = [store.safe_path(f / name) for f in folders]
        raw = primary.read_bytes()
        check(store.sha(raw) == match[2] == store.digest(other), "disk copies not identical")
        _, state, tensors = cp.decode(raw, entry["identity"], step)
        check(
            "rng.cpu" in tensors and "rng.cuda" in tensors and "opt.0.exp_avg" in tensors, "incomplete state"
        )
    check(
        state["curve"] == entry["curve"] and state["next_batch"] == 0 and state["sum"] == 0,
        "incomplete epoch",
    )
    check(
        set(params) == {k[6:] for k in tensors if k.startswith("model.")}
        and all(np.array_equal(tensors["model." + k], v) for k, v in params.items()),
        "export differs from checkpoint",
    )
    return len(files)


def inheritance(torch, seed, params):
    encoder = {k: v for k, v in params.items() if not k.startswith("head.")}
    torch.manual_seed(seed)
    cold = model.weights(model.network(torch))
    torch.manual_seed(seed)
    warm = model.weights(model.network(torch, encoder=encoder))
    check(
        all(np.array_equal(warm[k], encoder[k]) for k in encoder)
        and all(np.array_equal(warm[k], cold[k]) for k in ("head.weight", "head.bias")),
        "unpaired initialization",
    )
    pre = model.network(torch, pre=True).eval()
    x = torch.randn(12, 24, 6)
    with torch.inference_mode():
        torch.manual_seed(seed)
        pred, mask = pre(x)
        check(torch.all(mask.sum(1) == 6).item(), "mask count")
        new = x.clone()
        new[mask] += 1e3
        torch.manual_seed(seed)
        again, mask2 = pre(new)
        check(torch.equal(mask, mask2) and torch.equal(pred, again), "masked value leak")
        clean = model.pre_loss(torch, (pred, mask), x)
        x[~mask] += 1e3
        check(torch.equal(clean, model.pre_loss(torch, (pred, mask), x)), "unmasked target leak")


def replay(p, release):
    out = evaluate.OUT
    r = a.fa.read(out / "result.json")
    check(
        r["input"] == a.fa.read(out / "before.json")
        and r["input"]["weights"] == release
        and r["input"]["sealed"] == store.digest(a.ROOT / "sealed.json")
        and r["input"]["protocol"] == a.LOCK
        and r["input"]["evaluator"] == store.digest(evaluate.__file__)
        and r["input"]["archives"] == store.digest(a.ROOT / "archives.json")
        and len(a.verified()) == 24
        and r["tickets"] == store.digest(out / "tickets.jsonl")
        and r["forecasts"] == store.digest(out / "forecasts.npz"),
        "mismatched report",
    )
    rows = [json.loads(v) for v in (out / "tickets.jsonl").read_bytes().splitlines()]
    with np.load(out / "forecasts.npz", allow_pickle=False) as f:
        times = f["timestamp"].reshape(-1, 8)
        check(
            (times[:, :1] == times).all() and np.all(np.diff(times[:, 0]) >= 240 * 60000), "clock collision"
        )
        for role in p["arms"]:
            labels = f[role + "_flag"].reshape(-1, 8)
            expected = [(int(times[i, j]), p["assets"][j]) for i, j in zip(*np.nonzero(labels), strict=True)]
            selected = [row for row in rows if row["arm"] == role]
            check(expected == [(v["time"], v["asset"]) for v in selected], "ledger not linked")
            for level in ("base", "stress"):
                totals = r["total"][role]["books"]["signal"][level]
                check(
                    len(selected) == totals["tickets"]
                    and abs(sum(e["cashflows"][level]["net"] for e in selected) - (totals["net"] or 0))
                    < 1e-7,
                    "cashflow mismatch",
                )
        check(len(times) == sum(v["available"] for v in r["coverage"].values()), "missing samples")
    return {"windows": len(times), "ticket_rows": len(rows), "result": store.digest(out / "result.json")}


def run():
    import torch

    torch.set_num_threads(1)
    p = a.plan()
    spec = train.validated()
    disks = bk.open_pair()
    release = rel.locate("patch24-weights", spec["source"])
    counts = {}
    parents = {}
    for e in spec["members"]:
        pre = e["arm"] == "pre"
        steps = expected_steps(p, spec["data"], pre)
        with np.load(train.OUT / e["file"], allow_pickle=False) as params:
            counts[e["job"]] = snapshots(disks, e, steps, dict(params))
            if pre:
                inheritance(torch, e["seed"], dict(params))
                parents[e["seed"]] = e["sha256"]
            else:
                check(e["parent"] == (parents[e["seed"]] if e["arm"] == "ssl" else None), "bad encoder link")
    record = {
        "checkpoints": counts,
        "per_disk": sum(counts.values()),
        "verified_disks": len(disks),
        "weights": release,
        "updates": sum(x["steps"] for x in spec["members"]),
        "paired_seeds": len(parents),
        "max_export_error": max(x["parity"] or 0 for x in spec["members"]),
        "ledger": replay(p, release),
    }
    store.publish_file(a.ROOT / "reports/verification.json", data=store.encode(record))
    print({k: v for k, v in record.items() if k != "checkpoints"})


if __name__ == "__main__":
    run()
