"""Deterministic, GPU-only fine tuning from frozen pretraining. No holdout inputs."""

from pathlib import Path

import numpy as np

from scripts import spot_calibrated_model as prior
from scripts import spot_calibrated_train as parent
from scripts import spot_edge_train as export
from scripts import spot_model_checkpoint as cp
from scripts import spot_model_store as store
from scripts import spot_model_training as training
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_model as patch
from scripts import spot_tail_data as d
from scripts import spot_tail_model as m

ROOT, OUT, check = d.ROOT, d.OUT, store.require


def publish(previous, family, group, paths):
    files = {}
    for path in paths:
        parent.bk.put(files, path)
    return parent.rel.extend(previous, family, files, group, protocol=d.LOCK)


def sources():
    return [
        ROOT / "protocol.json",
        ROOT / "paired.json",
        ROOT / "incident.json",
        ROOT / "preflight.json",
        *[
            Path(f"scripts/spot_tail_{x}.py")
            for x in ("incident", "data", "model", "fit", "eval", "run")
        ],
        Path("tests/test_spot_tail_model.py"),
        Path("tests/test_spot_tail_research.py"),
        Path("docs/SPOT_TAIL_RISK.md"),
    ]


def code():
    paths = sources() + [
        Path(f"scripts/spot_{x}.py")
        for x in (
            "netprofit_train",
            "model_training",
            "calibrated_train",
            "model_checkpoint",
            "patch_features",
            "patch_model",
            "edge_data",
            "edge_eval",
            "calibrated_confirmation",
            "calibrated_archives",
            "calibrated_verify",
            "shadow_horizon_score",
            "train_scratch",
            "model_store",
            "model_release",
        )
    ]
    return {path.as_posix(): store.digest(store.safe_path(path)) for path in paths}


def forecast(torch, nets, x, s):
    return m.decode([patch.predict(torch, net, x) for net in nets], s)


def metrics(raw, rows):
    _, s, y, draw, drop, _ = rows
    return m.metrics(raw, y, draw, drop, s)


def choose(torch, disks, fit, rows, epochs):
    n, rem = divmod(fit["last_step"], epochs)
    check(n and rem == 0, "invalid epoch size")
    trajectory = []
    for epoch in range(1, epochs + 1):
        params = parent.checkpoint_params(disks, fit, epoch * n)
        raw = forecast(torch, [m.load(torch, params)], rows[0], rows[1])
        trajectory.append(metrics(raw, rows))
    best = prior.choose_epoch([r["score"] for r in trajectory])
    return best, trajectory, parent.checkpoint_params(disks, fit, best * n)


def calibrators(logits, rows):
    _, s, y, draw, drop, _ = rows
    raw = m.decode(logits, s)
    groups = m.calibrate(raw, y, draw, drop, s)
    return {
        "groups": groups,
        "affine": prior.calibrate(raw["pred"], y),
        "raw": metrics(raw, rows),
        "adjusted": metrics(m.adjust(raw, s, groups), rows),
        "constants": {
            "adverse": float(np.median(draw)),
            "downside": float(np.median(-y[y < 0])),
            "extreme": float((draw >= m.EXTREME - 1e-9).mean()),
            "q90": float(np.quantile(draw, 0.9)),
        },
    }


def verify_replicas(disks, r, params, p, rows):
    per = (rows + p["batch"] - 1) // p["batch"]
    steps = [
        i * per + j
        for i in range(p["epochs"])
        for j in (*range(p["save_every"], per, p["save_every"]), per)
    ]
    folders = [store.safe_path(disk.root / "checkpoints" / r["job"]) for disk in disks]
    names = [sorted(path.name for path in folder.glob("*.npz")) for folder in folders]
    check(
        len(names) == 2 and names[0] == names[1] and len(steps) == len(names[0]),
        "checkpoint set mismatch",
    )
    check(
        all(
            store.digest(folder / "identity.json") == r["identity"]
            for folder in folders
        ),
        "bad identity",
    )
    for step, name in zip(steps, names[0], strict=True):
        match = cp.FILENAME.fullmatch(name)
        data = (folders[0] / name).read_bytes()
        check(
            match
            and int(match[1]) == step
            and store.sha(data) == match[2] == store.digest(folders[1] / name),
            "checkpoint mismatch",
        )
        _, state, arrays = cp.decode(data, r["identity"], step)
        check(
            divmod(step, per) == (state["epoch"], state["next_batch"])
            and state["curve"] == r["curve"][: state["epoch"]]
            and {"rng.cpu", "rng.cuda", "opt.0.exp_avg"}.issubset(arrays),
            "bad restart data",
        )
        if step == per * r["selected_epoch"]:
            saved = {k[6:]: v for k, v in arrays.items() if k.startswith("model.")}
            check(
                saved.keys() == params.keys()
                and all(np.array_equal(v, params[k]) for k, v in saved.items()),
                "different exported parameters",
            )
    return len(steps)


def fit(p, release):
    before = code()
    baseline = parent.validated()
    rows, meta = d.matrix(p)
    pilot = d.read(ROOT / "preflight.json")
    check(
        pilot["lock"] == d.LOCK
        and pilot["hashes"] == meta["sha256"]
        and pilot["rows"] == meta["rows"],
        "preflight data no longer matches",
    )
    torch, room = tr.prepare_cuda()
    disks = parent.bk.open_pair()
    x, s, y, draw, drop, _ = rows["fit"]
    x_train = torch.as_tensor(x, device="cuda")
    y_train = torch.as_tensor(m.labels(y, draw, s, drop), device="cuda")
    print("GPU", torch.cuda.get_device_name(0), meta["rows"], flush=True)
    result, logits = [], {"transfer": [], "scratch": []}
    jobs = [
        (arm, seed, origin)
        for arm in logits
        for seed, origin in zip(p["seeds"], p["pretrained"], strict=True)
    ]
    for arm, seed, parent_seed in jobs:
        [entry] = [
            r
            for r in baseline["members"]
            if r["role"] == "pre" and r["seed"] == parent_seed
        ]
        initial = parent.read_weights(parent.OUT / entry["file"], entry["sha256"])
        encoder = {k: v for k, v in initial.items() if not k.startswith("head.")}
        if arm == "scratch":
            encoder = None
        job = f"tail15-{d.LOCK[:10]}-{arm}-{seed}"
        ids = {
            "arm": arm,
            "parent": entry["sha256"] if encoder else None,
            "protocol": d.LOCK,
            "source": release,
            "files": before,
            "data": meta["sha256"],
        }

        def notify(step, state, digest, tag=job):
            print(
                tag, step, state["epoch"], state["next_batch"], digest[:12], flush=True
            )

        net, r = training.fit(
            torch,
            room,
            disks,
            job,
            ids,
            lambda t, w=encoder: m.network(t, w),
            m.loss,
            x_train,
            y_train,
            seed=seed,
            epochs=p["epochs"],
            batch=p["batch"],
            group=8,
            lr=p["lr"],
            every=p["save_every"],
            notify=notify,
        )
        best, traj, params = choose(torch, disks, r, rows["select"], p["epochs"])
        net.load_state_dict(
            {k: torch.as_tensor(v) for k, v in params.items()}, strict=True
        )
        net.eval()
        cpu = patch.predict(torch, m.load(torch, params), rows["calibrate"][0])
        with torch.inference_mode():
            gpu = (
                net(torch.as_tensor(rows["calibrate"][0][:256], device="cuda"))
                .cpu()
                .numpy()
            )
        parity = float(np.max(np.abs(gpu - cpu[: len(gpu)])))
        check(parity < 1e-4, "CPU/CUDA mismatch")
        dest = OUT / f"{arm}-{seed}.npz"
        sha = export.publish_npz(dest, params)
        row = {
            "job": job,
            "seed": seed,
            "arm": arm,
            "pretrained": parent_seed if encoder else None,
            "parent": ids["parent"],
            "file": dest.name,
            "sha256": sha,
            "selected_epoch": best,
            "epochs": traj,
            "curve": r["curve"],
            "steps": r["last_step"],
            "identity": r["identity"],
            "parity": parity,
            "parameters": sum(v.size for v in params.values()),
        }
        row["replicas_per_disk"] = verify_replicas(
            disks, row, parent.read_weights(dest, sha), p, len(x)
        )
        print(
            "selected",
            seed,
            best,
            "parity",
            parity,
            "resumed",
            r["resume_step"],
            flush=True,
        )
        result.append(row)
        logits[arm].append(cpu)
        del net
    spec = {
        "protocol": d.LOCK,
        "source": release,
        "inputs": before,
        "data": meta,
        "members": result,
        "calibration": calibrators(logits["transfer"], rows["calibrate"]),
        "scratch_calibration": calibrators(logits["scratch"], rows["calibrate"]),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "permissions": p["permissions"],
    }
    check(before == code() and p == d.plan(), "inputs changed")
    store.publish_file(OUT / "model.json", data=store.encode(spec))
    store.publish_file(
        ROOT / "sealed.json",
        data=store.encode(
            {"protocol": d.LOCK, "model": store.digest(OUT / "model.json")}
        ),
    )


def validated():
    p = d.plan()
    d.model_id()
    spec = d.read(OUT / "model.json")
    check(
        spec["protocol"] == d.LOCK
        and spec["permissions"] == p["permissions"]
        and spec["inputs"] == code(),
        "source/model drift",
    )
    check(
        [(r["arm"], r["seed"]) for r in spec["members"]]
        == [(a, s) for a in ("transfer", "scratch") for s in p["seeds"]],
        "incomplete model",
    )
    for row in spec["members"]:
        check(
            row["file"] == f"{row['arm']}-{row['seed']}.npz"
            and (row["parent"] is None) == (row["arm"] == "scratch")
            and row["selected_epoch"]
            == prior.choose_epoch([x["score"] for x in row["epochs"]])
            and store.digest(store.safe_path(OUT / row["file"])) == row["sha256"],
            "unbound weights",
        )
    return p, spec


def run():
    p = d.plan()
    release = publish(
        p["parent_release"], "tail15-source", "cal15-validation", sources()
    )
    if not (ROOT / "sealed.json").exists():
        fit(p, release)
    _, spec = validated()
    check(spec["source"] == release, "unlinked checkpoint")
    weights = [
        OUT / "model.json",
        ROOT / "sealed.json",
        *[OUT / r["file"] for r in spec["members"]],
    ]
    publish(release, "tail15-weights", "tail15-source", weights)
    print("sealed", d.model_id(), flush=True)
