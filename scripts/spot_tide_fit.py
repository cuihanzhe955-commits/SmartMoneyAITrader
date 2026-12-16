"""Verified, resumable GPU training for the conditional direction and cost experiment, entirely offline."""

import time
from pathlib import Path

import numpy as np

from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as train
from scripts import spot_patch_model as patch
from scripts import spot_peer_fit as prior
from scripts import spot_swing_data as data
from scripts import spot_tail_data as d
from scripts import spot_tail_fit as base
from scripts import spot_tide_archives as archive
from scripts import spot_tide_model as model

ROOT = archive.ROOT
OUT = ROOT / "models"
LOCK = "f559542ef2c7e1cda452d14d379ca495d4b3f6e38b5c1a499b4df80009cc7654"
check = store.require


class CoolingWindow:
    """Bound accumulated waits for this single job. Never turn a negative GPU probe positive."""

    def __init__(self, probe, seconds=1800):
        self.probe = probe
        self.remaining = seconds

    def __call__(self):
        tries = 0
        while True:
            ok, detail = self.probe()
            if ok:
                return ok, detail
            check(
                self.remaining > 0,
                "GPU still busy or hot; resume from a verified checkpoint",
            )
            if tries % 12 == 0:
                print(
                    "GPU waiting", detail, "budget_s", round(self.remaining), flush=True
                )
            delay = min(5, self.remaining)
            start = time.monotonic()
            time.sleep(delay)
            self.remaining -= max(delay, time.monotonic() - start)
            tries += 1


def plan():
    f = store.safe_path(ROOT / "protocol.json")
    check(store.digest(f) == LOCK, "unregistered training or assessment")
    p = d.read(f)
    check(
        p["parent"] == d.read(prior.ROOT / "research-receipt.json")["receipt"]
        and not any(p["permissions"].values())
        and all(
            store.digest(store.safe_path(prior.ROOT / k)) == v
            for k, v in p["parent_hashes"].items()
        )
        and p["diagnosis"] == store.digest(ROOT / "diagnosis.json")
        and not (set(p["targets"]) & set(p["train_assets"])),
        "tide lineage or permissions changed",
    )
    return p


def sources():
    return [
        ROOT / "protocol.json",
        ROOT / "diagnosis.json",
        *sorted(Path("scripts").glob("spot_tide_*.py")),
        *sorted(Path("tests").glob("test_spot_tide_*.py")),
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


def forecast(torch, nets, x):
    return model.decode([patch.predict(torch, net, x) for net in nets])


def select_epoch(torch, disks, r, rows, epochs):
    per, rem = divmod(r["last_step"], epochs)
    check(per > 0 and rem == 0, "incomplete optimizer steps")
    trace = []
    for epoch in range(1, epochs + 1):
        params = base.parent.checkpoint_params(disks, r, epoch * per)
        raw = forecast(torch, [model.load(torch, params)], rows[0])
        trace.append(model.assess(raw, rows))
    best = base.prior.choose_epoch([r["score"] for r in trace])
    return best, trace, base.parent.checkpoint_params(disks, r, best * per)


def fit(p, source):
    frozen = code()
    _, spec = prior.validated()
    rows, stats = data.matrix(p, spec["data"]["norm"])
    check(
        stats["rows"]["fit"] > 150000 and min(stats["rows"].values()) > 900,
        "insufficient 12h training data",
    )
    check(stats == spec["data"], "different training or calibration data")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    from scripts.weekly_learning_model import gpu_room

    gate = CoolingWindow(gpu_room)
    gate()
    torch, room = train.prepare_cuda()
    room.probe = gate
    disks = base.parent.bk.open_pair()
    x, _, y, *_ = rows["fit"]
    x_gpu = torch.as_tensor(x, device="cuda")
    y_gpu = torch.as_tensor(
        model.labels(y),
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
        tag = f"tide16-{LOCK[:10]}-{seed}"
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
        file = OUT / f"tide-{seed}.npz"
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
    prediction = model.decode(calibration_logits)
    check(p == plan() and frozen == code(), "source changed during training")
    info = {
        "protocol": LOCK,
        "source": source,
        "files": frozen,
        "data": stats,
        "members": results,
        "calibration_metrics": model.assess(prediction, cal),
        "market_up_prior": float(
            (y.reshape(-1, 8)[:, model.TARGETS].mean(1) > 0).mean()
        ),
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
            r["file"] == f"tide-{r['seed']}.npz"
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
        and proof["stable"]
        and not proof["network"],
        "offline checks missing or stale",
    )
    source = inputs_parent(p["parent"], "tide16-source", "peer15-validation", sources())
    if not (ROOT / "sealed.json").exists():
        check(
            not any(
                (ROOT / n).exists()
                for n in (
                    "public",
                    "daily-klines",
                    "archives.json",
                    "daily-history.json",
                )
            ),
            "unexpected pretraining panel",
        )
        fit(p, source)
    _, spec = validated()
    check(source == spec["source"], "training lineage changed")
    receipt = inputs_parent(
        source,
        "tide16-weights",
        "tide16-source",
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
