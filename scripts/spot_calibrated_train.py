"""GPU continuation with immutable lineage, checkpoint selection and out-of-fit calibration."""

from pathlib import Path

import numpy as np

from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as payoff
from scripts import spot_edge_train as write
from scripts import spot_model_backup as bk
from scripts import spot_model_release as rel
from scripts import spot_model_store as store
from scripts import spot_model_training as training
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_model as patch
from scripts import spot_patch_resume as recover
from scripts import spot_patch_train as pre

OUT = cfg.ROOT / "models"
check = store.require
ACTIONS = ("pre", "fine")


def source_files():
    return [
        cfg.ROOT / "protocol.json",
        *[Path(f"scripts/spot_calibrated_{k}.py") for k in ("inputs", "model", "train", "run")],
        Path("tests/test_spot_calibrated_model.py"),
        Path("tests/test_spot_calibrated_inputs.py"),
    ]


def publish(previous, family, group, paths):
    files = {}
    for path in paths:
        bk.put(files, path)
    return rel.extend(previous, family, files, group, protocol=cfg.LOCK)


def read_weights(path, digest):
    f = store.safe_path(path)
    check(store.digest(f) == digest, "weight mismatch")
    with np.load(f, allow_pickle=False) as arrays:
        return dict(arrays)


def initial_params(old_seed):
    [origin] = [e for e in pre.validated()["members"] if e["seed"] == old_seed and e["arm"] == "pre"]
    return read_weights(pre.OUT / origin["file"], origin["sha256"]), origin["sha256"]


def factory(role, initial):
    check(role in ACTIONS, "unexpected phase")

    def build(torch):
        if role == "pre":
            net = patch.network(torch, pre=True)
            net.load_state_dict({k: torch.as_tensor(v) for k, v in initial.items()}, strict=True)
            return net
        return payoff.network(torch, encoder={k: v for k, v in initial.items() if not k.startswith("head.")})

    return build


def checkpoint_params(stores, r, step):
    snapshots = [recover.snapshot(v.root / "checkpoints" / r["job"], step, r["identity"]) for v in stores]
    check(snapshots[0][0].name == snapshots[1][0].name, "snapshot replicas differ")
    _, cursor, values = snapshots[0][1]
    check(cursor["next_batch"] == 0, "not an epoch checkpoint")
    return {k.removeprefix("model."): v for k, v in values.items() if k.startswith("model.")}


def score_epochs(torch, p, stores, r, rows):
    count = p["fine_epochs"]
    per, rem = divmod(r["last_step"], count)
    check(per > 0 and rem == 0, "invalid step count")
    trajectory = []
    for epoch in range(1, count + 1):
        params = checkpoint_params(stores, r, epoch * per)
        pred = payoff.decode([patch.predict(torch, payoff.load(torch, params), rows["select"])])
        trajectory.append(payoff.assess_epoch(pred, rows["select_truth"], rows["select_drop"]))
    best = payoff.choose_epoch([row["score"] for row in trajectory])
    return trajectory, best, checkpoint_params(stores, r, best * per)


def configure(p, role, seed):
    return {
        "seed": seed,
        "epochs": p[role + "_epochs"],
        "group": 8,
        "lr": p[role + "_lr"],
        "batch": p["batch"],
        "every": p["save_every"],
    }


def fit(p, source):
    rows, info = cfg.matrix(p)
    torch, room = tr.prepare_cuda()
    stores = bk.open_pair()
    inputs = {k: torch.as_tensor(rows[k], device="cuda") for k in ("hourly", "supervised", "labels")}
    files = {f.as_posix(): store.digest(f) for f in source_files()}
    members, forecasts = [], []
    print("cuda", torch.cuda.get_device_name(0), torch.__version__, info["rows"], flush=True)
    for seed, old in zip(p["seeds"], p["paired_pre"], strict=True):
        params, parent = initial_params(old)
        for role in ACTIONS:
            is_pre = role == "pre"
            job = f"cal15-{cfg.LOCK[:10]}-{role}-{seed}"
            x = inputs["hourly"] if is_pre else inputs["supervised"]
            y = x if is_pre else inputs["labels"]
            ids = {
                "role": role,
                "data": info["sha256"],
                "source": source,
                "protocol": cfg.LOCK,
                "parent": parent,
                "files": files,
            }

            def notify(step, state, digest, name=job):
                if state["next_batch"] == 0:
                    print(name, step, state["epoch"], round(state["curve"][-1], 7), digest[:16], flush=True)

            net, r = training.fit(
                torch,
                room,
                stores,
                job,
                ids,
                factory(role, params),
                patch.pre_loss if is_pre else payoff.loss,
                x,
                y,
                **configure(p, role, seed),
                notify=notify,
            )
            best = p[role + "_epochs"]
            trajectory = []
            parity = None
            if is_pre:
                params = checkpoint_params(stores, r, r["last_step"])
                check(
                    all(np.array_equal(v, params[k]) for k, v in patch.weights(net).items()),
                    "pre export mismatch",
                )
            else:
                trajectory, best, params = score_epochs(torch, p, stores, r, rows)
                pred = patch.predict(torch, payoff.load(torch, params), rows["calibration"])
                forecasts.append(pred)
                net.load_state_dict({k: torch.as_tensor(v) for k, v in params.items()}, strict=True)
                with torch.inference_mode():
                    gpu = net(torch.as_tensor(rows["calibration"][:256], device="cuda")).cpu().numpy()
                parity = float(np.max(np.abs(gpu - pred[:256])))
                check(parity < 1e-4, "CPU/GPU forecast mismatch")
                print("selected", seed, best, trajectory[best - 1], flush=True)
            dest = OUT / f"{role}-{seed}.npz"
            digest = write.publish_npz(dest, params)
            reread = read_weights(dest, digest)
            check(
                reread.keys() == params.keys()
                and all(np.array_equal(reread[k], v) for k, v in params.items()),
                "published weights do not match checkpoint",
            )
            members.append(
                {
                    "role": role,
                    "seed": seed,
                    "origin_seed": old,
                    "parent": parent,
                    "file": dest.name,
                    "sha256": digest,
                    "job": job,
                    "identity": r["identity"],
                    "steps": r["last_step"],
                    "curve": r["curve"],
                    "validation": trajectory,
                    "selected_epoch": best,
                    "parity": parity,
                    "parameters": sum(v.size for v in params.values()),
                }
            )
            print("complete", job, "resume", r["resume_step"], digest[:16], flush=True)
            parent = digest
            del net
    raw = payoff.decode(forecasts)
    truth = rows["calibration_truth"]
    adjust = payoff.calibrate(raw["pred"], truth)
    corrected = raw["pred"] * adjust["slope"] + adjust["intercept"]
    cal = {
        "raw": payoff.assess_epoch(raw, truth, rows["calibration_drop"]),
        "corrected": payoff.assess_epoch({**raw, "pred": corrected}, truth, rows["calibration_drop"]),
        "gross_mean": float(truth.mean()),
        "raw_mean": float(raw["pred"].mean()),
        "adjusted_mean": float(corrected.mean()),
    }
    check(
        all(store.digest(f) == h for f, h in files.items()) and cfg.plan() == p,
        "sources changed during training",
    )
    spec = {
        "protocol": cfg.LOCK,
        "source": source,
        "files": files,
        "data": info,
        "members": members,
        "correction": adjust,
        "calibration": cal,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "permissions": p["permissions"],
    }
    print("calibration", adjust, cal, flush=True)
    store.publish_file(OUT / "model.json", data=store.encode(spec))
    seal = {"protocol": cfg.LOCK, "source": source, "model": store.digest(OUT / "model.json")}
    store.publish_file(cfg.ROOT / "sealed.json", data=store.encode(seal))
    return validated()


def validated():
    p = cfg.plan()
    receipt = cfg.old.fa.read(store.safe_path(cfg.ROOT / "sealed.json"))
    check(
        receipt["protocol"] == cfg.LOCK
        and receipt["model"] == store.digest(store.safe_path(OUT / "model.json")),
        "unsealed candidate",
    )
    spec = cfg.old.fa.read(OUT / "model.json")
    check(
        spec["source"] == receipt["source"]
        and spec["protocol"] == cfg.LOCK
        and spec["files"] == {f.as_posix(): store.digest(store.safe_path(f)) for f in source_files()}
        and spec["permissions"] == p["permissions"],
        "source mismatch",
    )
    check(
        [(e["seed"], e["role"]) for e in spec["members"]]
        == [(seed, k) for seed in p["seeds"] for k in ACTIONS],
        "missing or reordered members",
    )
    for j, old in enumerate(p["paired_pre"]):
        _, parent = initial_params(old)
        for e in spec["members"][2 * j : 2 * j + 2]:
            check(
                e["origin_seed"] == old
                and parent == e["parent"]
                and e["file"] == f"{e['role']}-{e['seed']}.npz",
                "broken lineage",
            )
            if e["role"] == "fine":
                scores = [q["score"] for q in e["validation"]]
                check(
                    len(scores) == p["fine_epochs"] and payoff.choose_epoch(scores) == e["selected_epoch"],
                    "wrong epoch",
                )
            parent = store.digest(store.safe_path(OUT / e["file"]))
            check(parent == e["sha256"], "candidate artifact changed")
    return spec


def run():
    p = cfg.plan()
    check(
        not (cfg.ROOT / "archives.json").exists() and not (cfg.ROOT / "holdout/before.json").exists(),
        "evaluation cannot be followed by retraining this candidate",
    )
    with store.exclusive(cfg.ROOT / "fit.lock"):
        source = publish(p["parent"], "cal15-source", "patch24-validation", source_files())
        spec = validated() if (cfg.ROOT / "sealed.json").exists() else fit(p, source)
        check(spec["source"] == source, "wrong release")
        files = [OUT / "model.json", cfg.ROOT / "sealed.json", *[OUT / e["file"] for e in spec["members"]]]
        publish(source, "cal15-weights", "cal15-source", files)
        print("sealed", store.digest(OUT / "model.json"), flush=True)


if __name__ == "__main__":
    run()
