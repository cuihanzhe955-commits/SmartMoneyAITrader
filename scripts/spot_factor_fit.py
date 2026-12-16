"""Frozen six-coin market/relative net-payoff experiment. Historical inference only."""

from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_choice_fit as cash
from scripts import spot_choice_policy as policy
from scripts import spot_echo_panel as repaired
from scripts import spot_factor_archives as archives
from scripts import spot_factor_model as model
from scripts import spot_factor_train as trainer
from scripts import spot_model_store as store
from scripts import spot_spread_train as train

ROOT = archives.ROOT
OUT = ROOT / "models"
previous = cash.previous
check = store.require
read = cash.read


def code():
    paths = sorted(
        [
            *Path("scripts").glob("spot_factor_*.py"),
            *Path("tests").glob("test_spot_factor_*.py"),
            *Path("tests").glob("spot_factor_*_check.py"),
        ]
    )
    return {f.as_posix(): store.digest(store.safe_path(f)) for f in paths}


def parent():
    p, spec = cash.validated()
    r = read(repaired.ROOT / "verified.json")
    check(
        r["verified"]
        and r["execution"] == "none"
        and not r["promotion"]
        and r["result"] == store.digest(repaired.ROOT / "result.json")
        and r["boundary"] == store.digest(repaired.ROOT / "boundary.json")
        and r["recovery"] == store.digest(repaired.ROOT / "recovery.json"),
        "prior trial not verified",
    )
    for f, h in read(repaired.ROOT / "recovery.json")["code"].items():
        check(store.digest(store.safe_path(f)) == h, "prior code changed")
    for group, items in r["groups"].items():
        for kind, h in items.items():
            check(
                store.digest(repaired.ROOT / f"{group}-{kind}.json") == h,
                "changed prior group",
            )
    return p, spec, r["receipt"]


def contract():
    prior, _, receipt = parent()
    evidence = read(ROOT / "test-proof.json")
    check(
        evidence["rc"] == 0
        and evidence["offline"]
        and evidence["cleaned"]
        and evidence["code"] == code()
        and {f for f in code() if f.startswith("tests/")} <= set(evidence["files"])
        and store.digest(store.safe_path(ROOT / "audit" / evidence["log"]))
        == evidence["log_hash"],
        "unverified tests",
    )
    groups = archives.groups()
    targets = [s for a in groups.values() for s in a if s not in ("BTCUSDT", "ETHUSDT")]
    excluded = set(
        prior["targets"] + prior["train_assets"] + cash.parent()[0]["targets"]
    )
    check(
        len(set(targets)) == 12 and not excluded.intersection(targets), "already scored"
    )
    inherit = (
        "fit",
        "select",
        "calibrate",
        "train_assets",
        "months",
        "costs",
        "permissions",
        "seeds",
        "epochs",
        "batch",
        "lr",
        "save_every",
        "supplemental",
        "sources",
        "decision_offset",
        "terminal",
    )
    p = {k: prior[k] for k in inherit}
    p.update(
        parent=receipt,
        code=code(),
        test=store.digest(ROOT / "test-proof.json"),
        groups=groups,
        targets=targets,
        checksums=store.digest(ROOT / "source-checksums.json"),
        candidates=store.digest(ROOT / "candidates.json"),
        prior_result=store.digest(repaired.ROOT / "verified.json"),
        primary="factor",
        comparison="choice",
        controls=list(policy.NAMES),
        method="Separate heads fit the six-asset mean net return and centered asset residual. Equal-weight MSE on both added to the prior cash-aware loss. Decode their sum back to gross once; identical 12h risk vetoes, reserve, costs, ranking and schedule. No thresholds fitted on holdout.",
        sample="New target assets, calendar 2025-10 to 2026-11 reused, BTC/ETH shared. Month-start decisions separately. Complete prior-pinned archives only. No substitution after forecast seal.",
        cleaning="At most one contiguous byte-identical duplicate block per archive, attested by official daily archive and both hashes. Require full ordered UTC minute grid. Never interpolate.",
        checks=prior["checks"]
        + " Additionally require paired and ex-strongest gains vs Choice and more primary entries than Choice. Candidate means Factor here.",
        computation="Measure GPU temperature, margin, load, throttle and VRAM every 14 steps, automatic CPU fallback. No live connection, promotion or order.",
    )
    check(
        not any(p["permissions"].values())
        and len(archives.pins(p)) == 168
        and len(archives.sources(p)) == 196,
        "scope",
    )
    return p


def freeze():
    check(
        not any(
            (ROOT / k).exists()
            for k in (
                "public",
                "daily-klines",
                "archives.json",
                "models",
                "sealed.json",
                "protocol.json",
            )
        ),
        "unexpected pre-freeze data",
    )
    p = contract()
    p["frozen_utc"] = datetime.now(UTC).isoformat()
    store.publish_file(ROOT / "protocol.json", data=store.encode(p))
    print("frozen", store.digest(ROOT / "protocol.json"), len(p["code"]), flush=True)


def plan():
    p = read(ROOT / "protocol.json")
    check(
        {k: v for k, v in p.items() if k != "frozen_utc"} == contract(),
        "plan or code drift",
    )
    return p


def extend(revision, family, prior, paths):
    files = {}
    for f in paths:
        previous.base.parent.bk.put(files, f)
    check(len(paths) == len(files), "duplicate backup input")
    return previous.release.extend(
        revision, family, files, prior, protocol=store.digest(ROOT / "protocol.json")
    )


def nets(torch, spec):
    out = []
    for m in spec["members"]:
        params = previous.base.parent.read_weights(OUT / m["file"], m["sha256"])
        net = model.network(torch)
        train.restore(torch, net, params)
        out.append(net.eval())
    return out


def predict(torch, network, x):
    return model.decode([train.patch.predict(torch, net, x) for net in network])


def fit(torch, p, source):
    _, parent_spec = previous.validated()
    _, quality_spec, _ = parent()
    check(
        [m["initial"] for m in quality_spec["members"]]
        == [m["sha256"] for m in parent_spec["members"]],
        "different initial weights",
    )
    data, stats = previous.data.matrix(p, parent_spec["data"]["norm"])
    check(stats == parent_spec["data"], "training split changed")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    disks = previous.base.parent.bk.open_pair()
    check(disks[0].root.drive != disks[1].root.drive, "not independent backup volumes")

    def objective(part):
        return data[part][2]

    xy = (data["fit"][0], model.labels(objective("fit")))
    select = (data["select"][0], objective("select"))
    lock = store.digest(ROOT / "protocol.json")
    results = []
    for seed, parent_member in zip(p["seeds"], parent_spec["members"], strict=True):
        initial = previous.base.parent.read_weights(
            previous.OUT / parent_member["file"], parent_member["sha256"]
        )
        identity = {
            "plan": lock,
            "source": source,
            "input": stats["sha256"],
            "initial": parent_member["sha256"],
        }
        params, info = trainer.train(
            torch,
            disks,
            f"factor16-{lock[:12]}-{seed}",
            identity,
            initial,
            xy,
            select,
            p,
            seed,
        )
        file = f"factor-{seed}.npz"
        info.update(
            initial=parent_member["sha256"],
            file=file,
            sha256=previous.base.export.publish_npz(OUT / file, params),
        )
        results.append(info)
        print("member", seed, info["steps"], "epoch", info["epoch"], flush=True)
    spec = {
        "protocol": lock,
        "source": source,
        "members": results,
        "data": stats,
        "execution": "none",
        "promotion": False,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
    }
    forecast = predict(torch, nets(torch, spec), data["calibrate"][0])
    spec["calibration_metrics"] = model.metrics(forecast, objective("calibrate"))
    spec["score_unit"] = (
        "gross bp sent to frozen risk engine; soft weights used for training only"
    )
    print(
        "factor calibration loss",
        spec["calibration_metrics"]["score"],
        flush=True,
    )
    check(p == plan(), "source drift during fit")
    store.publish_file(OUT / "model.json", data=store.encode(spec))
    store.publish_file(
        ROOT / "sealed.json",
        data=store.encode(
            {"protocol": lock, "model": store.digest(OUT / "model.json")}
        ),
    )


def validated():
    p = plan()
    seal = read(ROOT / "sealed.json")
    spec = read(OUT / "model.json")
    check(
        seal
        == {
            "model": store.digest(OUT / "model.json"),
            "protocol": store.digest(ROOT / "protocol.json"),
        }
        and spec["protocol"] == seal["protocol"]
        and spec["execution"] == "none"
        and not spec["promotion"]
        and spec["data"] == read(ROOT / "dataset.json")
        and [m["seed"] for m in spec["members"]] == p["seeds"],
        "export changed",
    )
    for m in spec["members"]:
        check(
            m["file"] == f"factor-{m['seed']}.npz"
            and store.digest(store.safe_path(OUT / m["file"])) == m["sha256"]
            and len(m["trace"]) == p["epochs"]
            and m["epoch"]
            == min(range(1, p["epochs"] + 1), key=lambda i: m["trace"][i - 1]["score"]),
            "invalid seed export or selected epoch",
        )
    return p, spec


def run():
    p = plan()
    paths = [Path(f) for f in p["code"]] + [
        ROOT / k
        for k in (
            "groups.json",
            "candidates.json",
            "source-checksums.json",
            "protocol.json",
            "test-proof.json",
        )
    ]
    paths.append(repaired.ROOT / "verified.json")
    paths.extend(sorted((ROOT / "pins").glob("*.json")))
    source = extend(p["parent"], "factor16-source", "choice16-replay", paths)
    if not (ROOT / "sealed.json").exists():
        check(
            not any(
                (ROOT / k).exists()
                for k in (
                    "public",
                    "archives.json",
                    "daily-klines",
                    "daily-history.json",
                )
            ),
            "early holdout access",
        )
        fit(train.prepare(), p, source)
    _, spec = validated()
    check(spec["source"] == source, "unexpected model source")
    receipt = extend(
        source,
        "factor16-weights",
        "factor16-source",
        [
            ROOT / "dataset.json",
            ROOT / "sealed.json",
            OUT / "model.json",
            *[OUT / m["file"] for m in spec["members"]],
        ],
    )
    store.publish_file(
        ROOT / "replicas.json",
        data=store.encode(
            {"receipt": receipt, "model": store.digest(OUT / "model.json")}
        ),
    )
    print("sealed", receipt, flush=True)
