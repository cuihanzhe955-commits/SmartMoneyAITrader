"""Versioned offline warm-start on the original training period. Does not read the test prices."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from scripts import spot_edge_archives as a
from scripts import spot_edge_model as model
from scripts import spot_flow_archives as fa
from scripts import spot_flow_data as fd
from scripts import spot_flow_train as teacher
from scripts import spot_model_backup as backup
from scripts import spot_model_release as rel
from scripts import spot_model_store as store
from scripts import spot_model_training as training
from scripts import spot_netprofit_train as tr
from scripts import spot_regime_train as rt

ROOT = a.ROOT
OUT = ROOT / "models"
require = store.require


def protocol_inputs(p):
    return {
        "protocol": a.LOCK,
        "receipt": p["receipt"],
        "parent": p["parent"],
        "sources": {
            Path(mod.__file__).name: store.digest(mod.__file__)
            for mod in (a, model, training, fd, fa, teacher, tr, rt)
        },
        "trainer": store.digest(__file__),
    }


def members(p):
    require(p["receipt"] == teacher.RECEIPT, "unknown training matrix")
    return teacher.load(fa.plan(), p["parent"])


def publish_npz(dest, arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    raw = buf.getvalue()
    store.publish_file(dest, data=raw)
    return store.sha(raw)


def forecast(nets, features, scale):
    return model.decode(np.stack([rt.forward(w, features) for w in nets]), scale)


def load_model(p):
    seal = fa.read(ROOT / "sealed.json")
    file = OUT / "model.json"
    require(seal["protocol"] == a.LOCK and seal["model"] == store.digest(file), "changed model")
    spec = fa.read(file)
    require(
        spec["inputs"] == protocol_inputs(p)
        and spec["norm"] == store.digest(fa.ROOT / "models/norm.npz")
        and not spec["live"]
        and not spec["promotion"],
        "untrusted lineage",
    )
    return rt.load_role(OUT, spec["members"], p["seeds"]), spec["bias"]


def register_source(p):
    files = {}
    for f in (
        ROOT / "protocol.json",
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("scripts/spot_edge_model.py"),
        Path("scripts/spot_edge_archives.py"),
        Path("tests/test_spot_edge_model.py"),
    ):
        backup.put(files, f)
    return rel.extend(p["history"], "edge-source", files, "dec14-flow-v1", inputs=protocol_inputs(p))


def train(p, src):
    old = fa.plan()
    norm, parents, _ = members(p)
    parent_spec = fa.read(fa.ROOT / "models/model.json")
    data = fd.arrays(old, "fit", teacher.RECEIPT)
    require(len(data["X"]) == parent_spec["train_rows"], "training coverage changed")
    X = teacher.transform(data["X"], norm, "flow")
    Y = model.targets(data)
    print("validated", len(X), "rows", len(p["seeds"]), "members", flush=True)
    del data
    torch, room = tr.prepare_cuda()
    x = torch.as_tensor(X, device="cuda")
    y = torch.as_tensor(Y, device="cuda")
    require(torch.isfinite(x).all().item() and torch.isfinite(y).all().item(), "training nonfinite")
    stores = backup.open_pair()
    common = protocol_inputs(p)
    rows = []
    for seed, weights, info in zip(p["seeds"], parents["flow"], parent_spec["members"]["flow"], strict=True):
        name = f"edge01-{a.LOCK[:12]}-{seed}"
        inputs = dict(common, seed_source=info["sha256"], release=src)

        def factory(module, initial=weights):
            return model.network(module, initial)

        def progress(step, cursor, digest, member=seed):
            if cursor["next_batch"] == 0:
                print(member, step, "epoch", cursor["epoch"], digest[:12], flush=True)

        net, record = training.fit(
            torch,
            room,
            stores,
            name,
            inputs,
            factory,
            model.loss,
            x,
            y,
            seed=seed,
            epochs=p["epochs"],
            batch=p["batch"],
            every=p["every"],
            lr=p["lr"],
            notify=progress,
        )
        out = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        with torch.inference_mode():
            expected = net(x[:2048]).cpu().numpy()
        parity = float(np.max(np.abs(rt.forward(out, X[:2048]) - expected)))
        require(parity < 1e-4, "export mismatch")
        path = OUT / f"{seed}.npz"
        digest = publish_npz(path, out)
        rows.append(
            {
                "seed": seed,
                "parent": info["sha256"],
                "sha256": digest,
                "file": path.name,
                "curve": record["curve"],
                "identity": record["identity"],
                "steps": record["last_step"],
                "parity": parity,
                "job": name,
            }
        )
        print(
            "member",
            seed,
            "from",
            record["resume_step"],
            "steps",
            record["last_step"],
            digest[:12],
            flush=True,
        )
    del x, y, X, Y
    cal = fd.arrays(old, "calibration", teacher.RECEIPT)
    require(len(cal["X"]) == parent_spec["calibration_rows"], "calibration coverage changed")
    v = forecast(rt.load_role(OUT, rows, p["seeds"]), teacher.transform(cal["X"], norm, "flow"), cal["scale"])
    bias = model.correction(v, cal, model.investible(len(cal["X"])))
    spec = {
        "inputs": common,
        "members": rows,
        "bias": bias,
        "norm": parent_spec["norm"],
        "live": False,
        "promotion": False,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "source_set": src,
        "train_rows": parent_spec["train_rows"],
        "calibration_rows": len(cal["X"]),
    }
    store.publish_file(OUT / "model.json", data=store.encode(spec))
    print("peak allocated", torch.cuda.max_memory_allocated(), "bias", bias, flush=True)


def run():
    p = a.plan()
    src = register_source(p)
    with store.exclusive(ROOT / "trainer.lock"):
        if not (OUT / "model.json").exists():
            train(p, src)
        else:
            require(fa.read(OUT / "model.json")["source_set"] == src, "wrong training set")
            print("previously trained, checking sealed weights without updates", flush=True)
        seal = {"model": store.digest(OUT / "model.json"), "protocol": a.LOCK}
        store.publish_file(ROOT / "sealed.json", data=store.encode(seal))
        load_model(p)
        files = {}
        for file in (ROOT / "sealed.json", OUT / "model.json", *(OUT / f"{s}.npz" for s in p["seeds"])):
            backup.put(files, file)
        return rel.extend(src, "edge-weights", files, "edge-source", **seal)


if __name__ == "__main__":
    run()
