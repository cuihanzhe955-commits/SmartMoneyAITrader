"""Frozen six-coin market/relative net-payoff experiment. Historical inference only."""

from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_choice_fit as cash
from scripts import spot_choice_policy as policy
from scripts import spot_conditional_fit as repaired
from scripts import spot_focusnet_archives as archives
from scripts import spot_focusnet_model as model
from scripts import spot_focusnet_train as trainer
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
            *Path("scripts").glob("spot_focusnet_*.py"),
            *Path("tests").glob("test_spot_focusnet_*.py"),
            *Path("tests").glob("spot_focusnet_*_check.py"),
        ]
    )
    return {f.as_posix(): store.digest(store.safe_path(f)) for f in paths}


def parent():
    p, spec = repaired.validated()
    r = read(repaired.ROOT / "verified.json")
    check(
        r["verified"]
        and r["execution"] == "none"
        and not r["promotion"]
        and r["result"] == store.digest(repaired.ROOT / "result.json")
        and r["boundary"] == store.digest(repaired.ROOT / "boundary.json")
        and r["report"] == store.digest(repaired.ROOT / "REPORT.md"),
        "prior trial not verified",
    )
    check(set(r["groups"]) == {"A", "B"}, "incomplete previous experiment")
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
    correction = Path("artifacts/dec16-pickbias-v1")
    status = read(correction / "complete.json")
    check(
        status["rc"] == 0
        and status["cleaned"]
        and status["execution"] == "none"
        and not status["promotion"]
        and status["source"] == store.digest(repaired.ROOT / "verified.json")
        and status["evidence"] == store.digest(correction / "evidence.json")
        and status["protocol"] == store.digest(correction / "protocol.json"),
        "invalid prior overlay",
    )
    for path, expected in read(correction / "protocol.json")["code"].items():
        check(store.digest(store.safe_path(path)) == expected, "overlay drift")
    eligibility = read(ROOT / "eligible.json")
    check(
        eligibility["manifest"] == store.digest(ROOT / "candidates.json")
        and eligibility["unsupported"] == [],
        "candidate compatibility drift",
    )
    targets = [s for a in groups.values() for s in a if s not in ("BTCUSDT", "ETHUSDT")]
    excluded = set(
        prior["targets"]
        + prior["train_assets"]
        + repaired.repaired.plan()["targets"]
        + cash.parent()[0]["targets"]
        + cash.validated()[0]["targets"]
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
        correction=store.digest(correction / "complete.json"),
        groups=groups,
        targets=targets,
        checksums=store.digest(ROOT / "source-checksums.json"),
        candidates=store.digest(ROOT / "candidates.json"),
        prior_result=store.digest(repaired.ROOT / "verified.json"),
        primary="focusnet",
        eligible=store.digest(ROOT / "eligible.json"),
        comparison="conditional",
        controls=[*policy.NAMES, "factor", "conditional", "residual_guard"],
        method="Retain the entire Conditional objective. Add 0.35 times squared error of predicted net payoff (250 bp units) weighted by detached within-panel softmax on those net predictions with temperature 0.5, including a zero-return cash alternative with mass six. No added debit to actual fills. Same seeds, selection metric, feature set, and filter/entry/exit policy. Compare on identical opportunities and actual entries.",
        sample="New target assets, calendar 2025-10 to 2026-11 reused, BTC/ETH shared. Month-start decisions separately. Complete prior-pinned archives only. No substitution after forecast seal.",
        cleaning="At most one contiguous byte-identical duplicate block per archive, attested by official daily archive and both hashes. Require full ordered UTC minute grid. Never interpolate.",
        checks=prior["checks"]
        + " Focusnet inherits all gates vs previous controls, also against conditional and residual_guard, including same-week and reranked robustness; no advantage may come from a single top week.",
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
            f"focus16-{lock[:12]}-{seed}",
            identity,
            initial,
            xy,
            select,
            p,
            seed,
        )
        file = f"focusnet-{seed}.npz"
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
        "focused calibration loss",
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
            m["file"] == f"focusnet-{m['seed']}.npz"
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
            "eligible.json",
            "candidates.json",
            "source-checksums.json",
            "protocol.json",
            "test-proof.json",
        )
    ]
    paths.append(repaired.ROOT / "verified.json")
    correction = Path("artifacts/dec16-pickbias-v1")
    paths.extend(
        correction / f
        for f in (
            "protocol.json",
            "complete.json",
            "REPORT.md",
            "evidence.json",
            "calibration.json",
        )
    )
    paths.extend(Path(f) for f in read(correction / "protocol.json")["code"])
    paths.extend(sorted((ROOT / "pins").glob("*.json")))
    source = extend(p["parent"], "focus16-source", "cond16-replay", paths)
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
        "focus16-weights",
        "focus16-source",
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
