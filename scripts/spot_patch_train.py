"""Paired local GPU experiment. All evaluation prices are read in a separate program."""

from pathlib import Path

import numpy as np

from scripts import spot_edge_train as ex
from scripts import spot_flow_train as ft
from scripts import spot_model_backup as bk
from scripts import spot_model_release as rel
from scripts import spot_model_store as store
from scripts import spot_model_training as training
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_archives as a
from scripts import spot_patch_features as features
from scripts import spot_patch_inputs as data
from scripts import spot_patch_model as model
from scripts import spot_train_scratch as scratch

OUT = a.ROOT / "models"
ARMS = ("pre", "scratch", "ssl")


def sources(p):
    files = {}
    for mod in (a, features, data, model, scratch):
        bk.put(files, Path(mod.__file__).resolve().relative_to(Path.cwd()))
    for file in (
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("tests/test_spot_train_scratch.py"),
        a.ROOT / "protocol.json",
        a.ROOT / "protocol-v2.json",
    ):
        bk.put(files, file)
    return rel.extend(p["parent"], "patch24-source", files, "acceptance", protocol=a.LOCK)


def export_release(src, index):
    files = {}
    for f in (OUT / "model.json", a.ROOT / "sealed.json"):
        bk.put(files, f)
    for entry in index["members"]:
        bk.put(files, OUT / entry["file"])
    return rel.extend(src, "patch24-weights", files, "patch24-source", protocol=a.LOCK)


def validated():
    p = a.plan()
    receipt = a.fa.read(a.ROOT / "sealed.json")
    a.check(
        receipt["protocol"] == a.LOCK and receipt["model"] == store.digest(OUT / "model.json"),
        "unsealed model",
    )
    spec = a.fa.read(OUT / "model.json")
    a.check(spec["protocol"] == a.LOCK and spec["source"] == receipt["source"], "unrecognized source")
    a.check(
        [(e["seed"], e["arm"]) for e in spec["members"]] == [(s, r) for s in p["seeds"] for r in ARMS],
        "unpaired member",
    )
    for e in spec["members"]:
        a.check(
            e["file"] == f"{e['arm']}-{e['seed']}.npz" and store.digest(OUT / e["file"]) == e["sha256"],
            "corrupt weights",
        )
    return spec


def fit(p, src):
    raw, supervised, labels, cal, cal_rows, info = data.matrix(p)
    print("matrix", info["hourly"], info["supervised"], info["calibration"], flush=True)
    torch, room = tr.prepare_cuda()
    stores = bk.open_pair()
    inputs = [torch.as_tensor(x, device="cuda") for x in (raw, supervised, labels)]
    entries = []
    forecasts = {k: [] for k in ARMS[1:]}
    identity = {
        "protocol": a.LOCK,
        "data": info["sha256"],
        "release": src,
        "code": {
            Path(mod.__file__).name: store.digest(mod.__file__)
            for mod in (model, data, features, a, tr, ft, training)
        },
        "trainer": store.digest(__file__),
    }
    for seed in p["seeds"]:
        parent = None
        encoder = None
        for role in ARMS:
            pre = role == "pre"
            key = "pre" if pre else "fine"
            name = f"patch24-{a.LOCK[:10]}-{role}-{seed}"
            x, y = (inputs[0], inputs[0]) if pre else inputs[1:]

            def factory(module, pretrain=pre, initial=encoder if role == "ssl" else None):
                return model.network(module, pre=pretrain, encoder=initial)

            def notify(step, cursor, digest, job=name):
                if cursor["next_batch"] == 0:
                    print(job, step, cursor["epoch"], round(cursor["curve"][-1], 7), digest[:12], flush=True)

            init = parent if role == "ssl" else None
            net, r = training.fit(
                torch,
                room,
                stores,
                name,
                dict(identity, role=role, encoder=init),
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
                notify=notify,
            )
            params = model.weights(net)
            dest = OUT / f"{role}-{seed}.npz"
            digest = ex.publish_npz(dest, params)
            with np.load(dest, allow_pickle=False) as f:
                a.check(
                    f.files == list(params) and all(np.array_equal(f[k], v) for k, v in params.items()),
                    "weight round trip mismatch",
                )
            if pre:
                parent = digest
                encoder = {k: v for k, v in params.items() if not k.startswith("head.")}
                parity = None
            else:
                cpu = model.load(torch, params)
                preds = model.predict(torch, cpu, cal)
                with torch.inference_mode():
                    check = net(torch.as_tensor(cal[:256], device="cuda")).cpu().numpy()
                parity = float(np.max(np.abs(check - preds[:256])))
                a.check(parity < 1e-4, "calibration parity failure")
                forecasts[role].append(preds)
            entries.append(
                {
                    "arm": role,
                    "seed": seed,
                    "file": dest.name,
                    "sha256": digest,
                    "parent": init,
                    "params": sum(v.size for v in params.values()),
                    "steps": r["last_step"],
                    "job": name,
                    "identity": r["identity"],
                    "curve": r["curve"],
                    "parity": parity,
                }
            )
            print("member", role, seed, r["last_step"], "resumed", r["resume_step"], digest[:12], flush=True)
            del net
    shifts = {role: ft.correction(model.decode(vals)["pred"], cal_rows) for role, vals in forecasts.items()}
    spec = {
        "protocol": a.LOCK,
        "source": src,
        "data": info,
        "members": entries,
        "correction": shifts,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "permissions": p["permissions"],
    }
    store.publish_file(OUT / "model.json", data=store.encode(spec))
    seal = {"protocol": a.LOCK, "model": store.digest(OUT / "model.json"), "source": src}
    store.publish_file(a.ROOT / "sealed.json", data=store.encode(seal))
    return validated()


def run():
    p = a.plan()
    a.check(not (a.ROOT / "holdout/result.json").exists(), "evaluation already sealed")
    src = sources(p)
    spec = fit(p, src)
    print("sealed", store.digest(a.ROOT / "sealed.json"), flush=True)
    export_release(src, spec)


if __name__ == "__main__":
    run()
