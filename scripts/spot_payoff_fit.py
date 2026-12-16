"""Verified, resumable GPU training for the frozen payoff study, entirely offline."""

from pathlib import Path

import numpy as np

from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as train
from scripts import spot_patch_model as patch
from scripts import spot_payoff_archives as archive
from scripts import spot_payoff_model as model
from scripts import spot_severity_data as data
from scripts import spot_severity_fit as prior
from scripts import spot_tail_data as d
from scripts import spot_tail_fit as base

ROOT = archive.ROOT
OUT = ROOT / "models"
LOCK = "943899a32ed2d7ddaac69ebee8dbaf992c1e655e23b822ac8a22550ef658dbbe"
check = store.require


def plan():
    f = store.safe_path(ROOT / "protocol.json")
    check(store.digest(f) == LOCK, "unregistered training or assessment")
    p = d.read(f)
    check(
        p["parent"] == d.read(prior.ROOT / "research-receipt.json")["receipt"]
        and not any(p["permissions"].values())
        and all(
            store.digest(store.safe_path(Path(k))) == v
            for k, v in p["parent_hashes"].items()
        )
        and not (set(p["targets"]) & set(p["train_assets"])),
        "payoff lineage or permissions changed",
    )
    return p


def sources():
    return [
        ROOT / "protocol.json",
        *sorted(Path("scripts").glob("spot_payoff_*.py")),
        *sorted(Path("tests").glob("test_spot_payoff_*.py")),
    ]


def code():
    files = prior.code()
    files.update({p.as_posix(): store.digest(store.safe_path(p)) for p in sources()})
    return files


def inputs_parent(revision, family, parent, paths):
    files = {}
    for path in paths:
        base.parent.bk.put(files, path)
    return release.extend(revision, family, files, parent, protocol=LOCK)


def forecast(torch, nets, x, s):
    return model.decode([patch.predict(torch, net, x) for net in nets], s)


def select_epoch(torch, disks, r, rows, epochs):
    per, rem = divmod(r["last_step"], epochs)
    check(per > 0 and rem == 0, "incomplete optimizer steps")
    trace = []
    for epoch in range(1, epochs + 1):
        params = base.parent.checkpoint_params(disks, r, epoch * per)
        raw = forecast(torch, [model.load(torch, params)], *rows[:2])
        _, scale, y, draw, *_ = rows
        mae = float(np.abs((raw["pred"] - y) / scale).mean())
        risk = float(np.square(raw["extreme"] - (draw >= 300 - 1e-9)).mean())
        win = float(
            np.square(raw["win"] - (train.after_cost(y, train.SLIP) > 0)).mean()
        )
        trace.append(
            {
                "score": mae + risk + win,
                "scaled_mae": mae,
                "risk_brier": risk,
                "win_brier": win,
            }
        )
    best = base.prior.choose_epoch([r["score"] for r in trace])
    return best, trace, base.parent.checkpoint_params(disks, r, best * per)


def fit(p, source):
    frozen = code()
    _, spec = prior.validated()
    config = {**p, "panels": {"cross": {"months": p["months"]}}}
    rows, stats = data.matrix(config, spec["data"]["norm"])
    check(stats == spec["data"], "training/calibration split drift")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    torch, room = train.prepare_cuda()
    disks = base.parent.bk.open_pair()
    x, s, y, draw, drop, _, _ = rows["fit"]
    x_gpu = torch.as_tensor(x, device="cuda")
    y_gpu = torch.as_tensor(
        np.column_stack((base.m.labels(y, draw, s, drop), s)).astype(np.float32),
        device="cuda",
    )
    print("device", torch.cuda.get_device_name(0), stats["rows"], flush=True)
    results = []
    calibration_logits = []
    for seed, entry in zip(p["seeds"], spec["members"], strict=True):
        w = base.parent.read_weights(prior.OUT / entry["file"], entry["sha256"])
        encoder = {
            k.removeprefix("sequence."): v
            for k, v in w.items()
            if k.startswith("sequence.")
        }
        tag = f"payoff15-{LOCK[:10]}-{seed}"
        ids = {
            "protocol": LOCK,
            "source": source,
            "files": frozen,
            "data": stats["sha256"],
            "encoder": entry["sha256"],
            "initial_epoch": entry["selected_epoch"],
        }

        def status(step, state, digest, job=tag):
            print(
                "checkpoint",
                job,
                step,
                state["epoch"],
                state["next_batch"],
                digest[:12],
                flush=True,
            )

        net, r = base.training.fit(
            torch,
            room,
            disks,
            tag,
            ids,
            lambda t, w=encoder: model.network(t, w),
            model.loss,
            x_gpu,
            y_gpu,
            seed=seed,
            epochs=p["epochs"],
            batch=p["batch"],
            group=8,
            lr=p["lr"],
            every=p["save_every"],
            notify=status,
        )
        best, trace, params = select_epoch(torch, disks, r, rows["select"], p["epochs"])
        net.load_state_dict(
            {k: torch.as_tensor(v) for k, v in params.items()}, strict=True
        )
        net.eval()
        cal = rows["calibrate"][0]
        cpu = patch.predict(torch, model.load(torch, params), cal)
        with torch.inference_mode():
            gpu = net(torch.as_tensor(cal[:256], device="cuda")).cpu().numpy()
        diff = float(np.max(np.abs(cpu[: len(gpu)] - gpu)))
        check(diff < 1e-4, "GPU and CPU forecast mismatch")
        file = OUT / f"payoff-{seed}.npz"
        sha = base.export.publish_npz(file, params)
        member = {
            "seed": seed,
            "job": tag,
            "file": file.name,
            "sha256": sha,
            "encoder": entry["sha256"],
            "steps": r["last_step"],
            "identity": r["identity"],
            "curve": r["curve"],
            "epochs": trace,
            "selected_epoch": best,
            "max_parity": diff,
            "parameters": sum(v.size for v in params.values()),
        }
        member["replicas_per_disk"] = base.verify_replicas(
            disks, member, base.parent.read_weights(file, sha), p, len(x)
        )
        results.append(member)
        calibration_logits.append(cpu)
        print(
            "member",
            seed,
            "epoch",
            best,
            "parity",
            diff,
            "resumed",
            r["resume_step"],
            flush=True,
        )
        del net
    cal = rows["calibrate"]
    prediction = model.decode(calibration_logits, cal[1])
    calibration = base.m.calibrate(prediction, cal[2], cal[3], cal[4], cal[1])
    check(p == plan() and frozen == code(), "source changed during training")
    info = {
        "protocol": LOCK,
        "source": source,
        "files": frozen,
        "data": stats,
        "members": results,
        "calibration": calibration,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "permissions": p["permissions"],
        "peak_allocated": torch.cuda.max_memory_allocated(),
    }
    store.publish_file(OUT / "model.json", data=store.encode(info))
    store.publish_file(
        ROOT / "sealed.json",
        data=store.encode(
            {"protocol": LOCK, "model": store.digest(OUT / "model.json")}
        ),
    )


def validated():
    p = plan()
    seal = d.read(store.safe_path(ROOT / "sealed.json"))
    spec = d.read(store.safe_path(OUT / "model.json"))
    check(
        seal == {"protocol": LOCK, "model": store.digest(OUT / "model.json")}
        and spec["files"] == code()
        and spec["protocol"] == LOCK
        and spec["permissions"] == p["permissions"]
        and spec["data"] == d.read(ROOT / "dataset.json")
        and [r["seed"] for r in spec["members"]] == p["seeds"],
        "candidate changed after selection",
    )
    for r in spec["members"]:
        check(
            r["file"] == f"payoff-{r['seed']}.npz"
            and len(r["epochs"]) == p["epochs"]
            and r["selected_epoch"]
            == base.prior.choose_epoch([v["score"] for v in r["epochs"]])
            and store.digest(store.safe_path(OUT / r["file"])) == r["sha256"],
            "candidate export mismatch",
        )
    return p, spec


def run():
    p = plan()
    proof = d.read(ROOT / "test-proof.json")
    check(
        proof["rc"] == 0
        and proof["code"] == code()
        and proof["cleaned"]
        and not proof["network"],
        "offline checks missing or stale",
    )
    source = inputs_parent(
        p["parent"], "payoff15-source", "severity15-validation", sources()
    )
    if not (ROOT / "sealed.json").exists():
        check(not (ROOT / "public").exists(), "unexpected pretraining test panel")
        fit(p, source)
    _, spec = validated()
    check(source == spec["source"], "training lineage changed")
    receipt = inputs_parent(
        source,
        "payoff15-weights",
        "payoff15-source",
        [
            ROOT / "dataset.json",
            ROOT / "sealed.json",
            OUT / "model.json",
            *[OUT / r["file"] for r in spec["members"]],
        ],
    )
    store.publish_file(
        ROOT / "replicas.json",
        data=store.encode(
            {"receipt": receipt, "model": store.digest(OUT / "model.json")}
        ),
    )
    print("sealed", receipt, flush=True)


def fetch():
    p, _ = validated()
    check(
        d.read(ROOT / "replicas.json")["model"] == store.digest(OUT / "model.json"),
        "weights not backed up",
    )
    records = archive.fetch(p)
    print(
        "verified public archives",
        len(records),
        sum(path.stat().st_size for path, _ in records.values()),
        flush=True,
    )
