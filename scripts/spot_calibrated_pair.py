"""Secondary control: same labeled rows, architecture, initialization stream and rule, no masked training."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_eval as ev
from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as model
from scripts import spot_calibrated_train as train
from scripts import spot_calibrated_verify as audit
from scripts import spot_model_store as store
from scripts import spot_patch_features as features
from scripts import spot_patch_model as patch
from scripts import spot_patch_verify as prior
from scripts import spot_train_scratch as scratch

DIR = cfg.ROOT / "matched"
LOCK = "c0de5ee7f4b2ed3f4b80345cd98edc02712c87e67c3c39bb525934b0fedf9a1f"
check = store.require


def protocol():
    file = cfg.ROOT / "before/matched-ablation.json"
    check(store.digest(store.safe_path(file)) == LOCK, "wrong treatment specification")
    params = cfg.old.fa.read(file)
    p = cfg.plan()
    check(
        params["primary"] == cfg.LOCK
        and params["seeds"] == p["seeds"]
        and params["sealed"] == store.digest(train.OUT / "model.json")
        and params["no_promotion"],
        "unlinked comparator",
    )
    return p, train.validated()


def isolation(torch, entry):
    # Both factories construct the same network before injecting the pretrained state.
    initial = train.read_weights(train.OUT / entry["file"], entry["sha256"])
    torch.manual_seed(entry["seed"])
    warm = patch.weights(train.factory("fine", initial)(torch))
    state = torch.get_rng_state()
    torch.manual_seed(entry["seed"])
    fresh = patch.weights(model.network(torch))
    check(
        torch.equal(torch.get_rng_state(), state) and fresh.keys() == warm.keys(),
        "changed RNG or architecture",
    )
    check(
        all(np.array_equal(fresh[k], warm[k]) for k in fresh if k.startswith("head.")),
        "prediction heads differ",
    )
    check(not np.array_equal(fresh["input.weight"], warm["input.weight"]), "encoder was not randomized")
    return store.sha(fresh["head.weight"].tobytes() + fresh["head.bias"].tobytes())


def fit():
    p, source = protocol()
    check(not (DIR / "result.json").exists(), "comparison already recorded")
    rows, info = cfg.matrix(p)
    check(info == source["data"], "development data mismatch")
    torch, room = train.tr.prepare_cuda()
    vaults = train.bk.open_pair()
    x, y = [torch.as_tensor(rows[k], device="cuda") for k in ("supervised", "labels")]
    entries, forecast = [], []
    for j, seed in enumerate(p["seeds"]):
        parent = source["members"][2 * j]
        check(parent["role"] == "pre" and parent["seed"] == seed, "unmatched seed")
        fingerprint = isolation(torch, parent)
        name = f"random15-{LOCK[:10]}-fine-{seed}"
        ident = {
            "protocol": LOCK,
            "training": store.digest(__file__),
            "architecture": store.digest(model.__file__),
            "data": info["sha256"],
            "paired_head": fingerprint,
            "encoder": "random",
        }

        def notify(step, cursor, digest, job=name):
            if cursor["next_batch"] == 0:
                print(job, step, cursor["epoch"], digest[:16], flush=True)

        net, record = train.training.fit(
            torch,
            room,
            vaults,
            name,
            ident,
            model.network,
            model.loss,
            x,
            y,
            **train.configure(p, "fine", seed),
            notify=notify,
        )
        progress, best, weights = train.score_epochs(torch, p, vaults, record, rows)
        dest = DIR / f"random15-{seed}.npz"
        key = train.write.publish_npz(dest, weights)
        raw = patch.predict(torch, model.load(torch, train.read_weights(dest, key)), rows["calibration"])
        forecast.append(raw)
        net.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()}, strict=True)
        with torch.inference_mode():
            compare = net(torch.as_tensor(rows["calibration"][:256], device="cuda")).cpu().numpy()
        parity = float(np.max(np.abs(compare - raw[:256])))
        check(parity < 1e-4, "matched export parity")
        entries.append(
            {
                "job": name,
                "seed": seed,
                "identity": record["identity"],
                "steps": record["last_step"],
                "validation": progress,
                "selected_epoch": best,
                "parity": parity,
                "file": dest.name,
                "sha256": key,
                "identical_head": fingerprint,
                "identical_rng": True,
                "warm_start": False,
            }
        )
        del net
    adjustment = model.calibrate(model.decode(forecast)["pred"], rows["calibration_truth"])
    primary = store.digest(train.OUT / "model.json")
    doc = {
        "protocol": LOCK,
        "control_for": primary,
        "code": store.digest(__file__),
        "members": entries,
        "correction": adjustment,
        "data": info["sha256"],
        "gpu": torch.cuda.get_device_name(0),
        "permissions": p["permissions"],
    }
    store.publish_file(DIR / "model.json", data=store.encode(doc))
    store.publish_file(
        DIR / "sealed.json", data=store.encode({"protocol": LOCK, "model": store.digest(DIR / "model.json")})
    )
    print("sealed", adjustment, store.digest(DIR / "model.json"), flush=True)


def validated():
    p, source = protocol()
    seal = cfg.old.fa.read(DIR / "sealed.json")
    check(seal == {"protocol": LOCK, "model": store.digest(DIR / "model.json")}, "unsealed random comparator")
    spec = cfg.old.fa.read(DIR / "model.json")
    check(
        spec["code"] == store.digest(__file__)
        and spec["protocol"] == LOCK
        and spec["data"] == source["data"]["sha256"]
        and spec["control_for"] == store.digest(train.OUT / "model.json"),
        "matched model mismatch",
    )
    check([e["seed"] for e in spec["members"]] == p["seeds"], "seed drift")
    vaults = train.bk.open_pair()
    steps = prior.expected_steps(p, source["data"]["rows"], False)
    for row in spec["members"]:
        check(
            row["job"] == f"random15-{LOCK[:10]}-fine-{row['seed']}"
            and row["file"] == f"random15-{row['seed']}.npz"
            and row["steps"] == steps[-1]
            and row["selected_epoch"] == model.choose_epoch([x["score"] for x in row["validation"]]),
            "epoch or seed drift",
        )
        folders = [v.root / "checkpoints" / row["job"] for v in vaults]
        for folder in folders:
            check(store.digest(store.safe_path(folder / "identity.json")) == row["identity"], "checkpoint id")
            check(len(list(folder.glob("*.npz"))) == len(steps), "wrong backup count")
        for step in steps:
            pair = [train.recover.snapshot(f, step, row["identity"]) for f in folders]
            check(pair[0][0].name == pair[1][0].name, "unmatched replicas")
        selected = train.checkpoint_params(
            vaults, row, row["steps"] // p["fine_epochs"] * row["selected_epoch"]
        )
        weights = train.read_weights(DIR / row["file"], row["sha256"])
        check(
            weights.keys() == selected.keys()
            and all(np.array_equal(v, selected[k]) for k, v in weights.items()),
            "export mismatch",
        )
    return p, source, spec


def replay():
    import torch

    torch.set_num_threads(1)
    p, source, spec = validated()
    inventory = ev.archives.verified()
    primary = cfg.old.fa.read(ev.OUT / "result.json")
    check(
        primary["input"] == ev.evaluation_id(p, source)
        and primary["forecasts"] == store.digest(ev.OUT / "forecasts.npz"),
        "unpaired primary results",
    )
    nets = [
        model.load(torch, train.read_weights(DIR / row["file"], row["sha256"])) for row in spec["members"]
    ]
    with np.load(ev.OUT / "forecasts.npz", allow_pickle=False) as file:
        reference = {k: file[k] for k in ("timestamp", "truth", "drop", "old_flag", "eligible")}
    monthly, blocks = {}, []
    for m in p["holdout"]:
        rows = [ev.archives.read(p, s, m, inventory) for s in p["assets"]]
        bars, tape = (np.stack(v, axis=1) for v in zip(*rows, strict=True))
        origin = ev.data.d.rd.start(m)
        mask = (reference["timestamp"] >= origin) & (reference["timestamp"] < origin + 60_000 * len(bars))
        stamp = reference["timestamp"][mask][::8]
        t = (stamp - origin) // 60_000 - 1
        check(np.array_equal(t, np.arange(1679, len(bars) - 241, 240)), "incomplete paired grid")
        inputs = features.normalize(features.patches(bars, tape, t), source["data"]["norm"])
        raw = model.decode([patch.predict(torch, net, inputs) for net in nets])
        v = {k: reference[k][mask] for k in ("old_flag", "eligible")}
        model.attach(v, raw, spec["correction"])
        for arm, rename in (("raw15", "random_raw15"), ("cal15", "random15")):
            for field in ("pred", "loss", "sd", "up", "net", "flag", "win"):
                v[rename + "_" + field] = v[arm + "_" + field]
        paths = ev.data.realize(bars, t, stamp, v)
        check(all(np.array_equal(v[k], reference[k][mask]) for k in reference), "different targets or masks")
        batch = (stamp, paths, v, ("random_raw15", "random15"))
        monthly[m] = ev.score.analyze(batch, p["assets"])
        blocks.append(batch)
    whole = ev.score.ev.pool(blocks)
    totals = ev.score.analyze(whole, p["assets"])
    ev.score.fe.reconcile(monthly, totals, whole[-1])
    tickets = [x for arm in whole[-1] for x in ev.score.tickets(whole, p["assets"], arm)]
    check(all(np.array_equal(whole[2][k], reference[k]) for k in reference), "full matched panel")
    audit.verify_tickets({"total": totals}, whole[2], tickets, {**p, "arms": whole[-1]})
    ledger = b"".join(store.encode(row) + b"\n" for row in tickets)
    store.publish_file(DIR / "tickets.jsonl", data=ledger)
    key = train.write.publish_npz(DIR / "forecasts.npz", whole[2])
    result = {
        "total": totals,
        "monthly": monthly,
        "tickets": store.sha(ledger),
        "forecasts": key,
        "protocol": LOCK,
        "model": store.digest(DIR / "model.json"),
        "primary": store.digest(ev.OUT / "result.json"),
        "secondary_only": True,
        "promotion": False,
        "reconciled": True,
    }
    store.publish_file(DIR / "result.json", data=store.encode(result))
    print(
        "matched inference verified", len(tickets), "tickets", store.digest(DIR / "result.json"), flush=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fit", "replay"))
    action = parser.parse_args().action
    root = Path(__file__).resolve().parents[1]
    exe = root / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
    check(sys.platform == "win32" and exe.is_file(), "CUDA environment unavailable")
    code = (
        "import sys\nfrom scripts.spot_train_scratch import _offline,_worker\n_worker(False)\n"
        "sys.addaudithook(_offline)\nfrom scripts import spot_calibrated_pair as pair\n"
        "with pair.store.exclusive(pair.cfg.ROOT/'matched.lock'):\n"
        f"    pair.{action}()"
    )
    with scratch.scratch() as tmp:
        proc = subprocess.run(
            [str(exe), "-B", "-s", "-X", "utf8", "-u", "-c", code],
            cwd=root,
            env=scratch.environment(tmp),
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW,
            check=False,
        )
    check(not tmp.exists(), "scratch cleanup")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
