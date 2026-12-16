"""Verified, resumable GPU training for the frozen severity study, entirely offline."""

from pathlib import Path

import numpy as np

from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as train
from scripts import spot_patch_model as patch
from scripts import spot_severity_archives as archive
from scripts import spot_severity_data as data
from scripts import spot_severity_model as model
from scripts import spot_tail_data as d
from scripts import spot_tail_fit as base

ROOT = archive.ROOT
OUT = ROOT / "models"
LOCK = "da6cc490cb5ece6e5557d657bb2a1948a82927f42821a54ff910179a8059f7f2"
check = store.require


def plan():
    f = store.safe_path(ROOT / "protocol.json")
    check(store.digest(f) == LOCK, "unregistered training or assessment")
    p = d.read(f)
    check(
        p["parent"] == d.LOCK
        and p["parent_model"] == d.model_id()
        and p["permissions"] == d.plan()["permissions"]
        and not any(p["permissions"].values())
        and all(
            store.digest(store.safe_path(Path(k))) == v
            for k, v in p["references"].items()
        ),
        "altered model or previous experiment",
    )
    check(
        not (set(p["panels"]["cross"]["assets"]) - {"BTCUSDT", "ETHUSDT"})
        & (set(p["train_assets"]) | set(p["panels"]["recent"]["assets"])),
        "new cross-section overlaps prior targets",
    )
    return p


def sources():
    return [
        ROOT / "protocol.json",
        ROOT / "incident.json",
        ROOT / "parity.json",
        *[
            Path("scripts", f"spot_severity_{name}.py")
            for name in (
                "incident",
                "model",
                "data",
                "control",
                "archives",
                "fit",
                "run",
            )
        ],
        *[
            Path("tests", f"test_spot_severity_{name}.py")
            for name in ("model", "archives", "control")
        ],
    ]


def code():
    files = base.code()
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
        trace.append(model.metrics(raw, rows))
    best = base.prior.choose_epoch([r["score"] for r in trace])
    return best, trace, base.parent.checkpoint_params(disks, r, best * per)


def fit(p, source):
    frozen = code()
    _, spec = base.validated()
    # Verify and restore the same three encoders. Optimizer/RNG state for these
    # new heads is separate from every historical checkpoint.
    rows, stats = data.matrix(p, spec["data"]["norm"])
    for phase in ("select", "calibrate"):
        check(
            stats["sha256"][phase][1:6] == spec["data"]["sha256"][phase][1:6],
            "non-feature selection or calibration rows changed",
        )
    check(stats["rows"]["fit"] > spec["data"]["rows"]["fit"], "no hourly expansion")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    torch, room = train.prepare_cuda()
    disks = base.parent.bk.open_pair()
    x, s, y, draw, drop, _, regime = rows["fit"]
    x_gpu = torch.as_tensor(x, device="cuda")
    y_gpu = torch.as_tensor(model.labels(y, draw, s, drop, regime), device="cuda")
    print("device", torch.cuda.get_device_name(0), stats["rows"], flush=True)
    results = []
    calibration_logits = []
    for seed, entry in zip(p["seeds"], spec["members"][:3], strict=True):
        check(entry["arm"] == "transfer", "bad model origin")
        w = base.parent.read_weights(d.OUT / entry["file"], entry["sha256"])
        encoder = {
            k.removeprefix("encoder."): v
            for k, v in w.items()
            if k.startswith("encoder.")
        }
        tag = f"severity15-{LOCK[:10]}-{seed}"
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
        file = OUT / f"joint-{seed}.npz"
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
    calibration = model.calibrate(prediction, cal)
    calibration["raw"] = model.metrics(prediction, cal)
    calibration["adjusted"] = model.metrics(
        model.adjust(prediction, cal[1], calibration), cal
    )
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
            r["file"] == f"joint-{r['seed']}.npz"
            and len(r["epochs"]) == p["epochs"]
            and r["selected_epoch"]
            == base.prior.choose_epoch([v["score"] for v in r["epochs"]])
            and store.digest(store.safe_path(OUT / r["file"])) == r["sha256"],
            "candidate export mismatch",
        )
    return p, spec


def run():
    p = plan()
    source = inputs_parent(
        p["parent_receipt"], "severity15-source", "tail15-diagnostics", sources()
    )
    if not (ROOT / "sealed.json").exists():
        check(not (ROOT / "public").exists(), "unexpected pretraining test panel")
        fit(p, source)
    _, spec = validated()
    check(source == spec["source"], "training lineage changed")
    receipt = inputs_parent(
        source,
        "severity15-weights",
        "severity15-source",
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
    for panel in ("cross", "recent"):
        print("start verified public panel", panel, flush=True)
        records = archive.fetch(p, panel)
        print(
            panel,
            len(records),
            sum(v["bytes"] for _, v in records.values()),
            flush=True,
        )
