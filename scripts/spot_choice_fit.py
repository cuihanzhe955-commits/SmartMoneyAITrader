"""Freeze a new cross-asset cohort. No candle download before immutable model export."""

from datetime import UTC, datetime
from pathlib import Path

from artifacts.dec16_paced_v1 import fit as previous
from scripts import spot_adapt_fit as adapt
from scripts import spot_choice_archives as archives
from scripts import spot_choice_model as model
from scripts import spot_choice_policy as policy
from scripts import spot_choice_train as trainer
from scripts import spot_clock_job as clock
from scripts import spot_exitguard_fit as prior
from scripts import spot_model_store as store
from scripts import spot_quality_fit as quality
from scripts import spot_relay_fit as relay
from scripts import spot_spread_fit as spread
from scripts import spot_spread_train as train

ROOT = archives.ROOT
OUT = ROOT / "models"
check = store.require
read = clock.read
SEEDS = (40501, 40507, 40513)


def code():
    paths = sorted(
        [
            *Path("scripts").glob("spot_choice_*.py"),
            *Path("tests").glob("test_spot_choice_*.py"),
            *Path("tests").glob("spot_choice_*_check.py"),
        ]
    )
    return {f.as_posix(): store.digest(store.safe_path(f)) for f in paths}


def parent():
    protocol, spec = prior.validated()
    r = read(prior.ROOT / "verified.json")
    evidence = read(ROOT / "diagnosis.json")
    check(
        r["verified"]
        and not r["promotion"]
        and r["execution"] == "none"
        and not r["diagnostic_only"]
        and r["result"]
        == store.digest(prior.ROOT / "result.json")
        == evidence["source"]
        and r["boundary"]
        == store.digest(prior.ROOT / "boundary.json")
        == evidence["boundary_hash"]
        and evidence["exploratory"]
        and evidence["execution"] == "none",
        "previous exit study changed",
    )
    return protocol, spec, r["receipt"]


def contract():
    prior, _, receipt = parent()
    proof = read(ROOT / "test-proof.json")
    check(
        proof["rc"] == 0
        and not proof["network"]
        and proof["stable"]
        and proof["cleaned"]
        and proof["code"] == code()
        and {f for f in code() if f.startswith("tests/")}
        <= {Path(k).as_posix() for k in proof["files"]},
        "choice regression missing",
    )
    p = {
        k: prior[k]
        for k in (
            "fit",
            "select",
            "calibrate",
            "train_assets",
            "months",
            "costs",
            "permissions",
        )
    }
    p.update(
        parent=receipt,
        code=code(),
        test=store.digest(ROOT / "test-proof.json"),
        diagnosis=store.digest(ROOT / "diagnosis.json"),
        checksums=store.digest(ROOT / "source-checksums.json"),
        groups={k: list(v) for k, v in archives.GROUPS.items()},
        targets=list(archives.TARGETS),
        supplemental={
            "windows": 13,
            "per_window": 16,
            "decisions": 208,
            "first_hour": 0,
            "last_hour": 60,
        },
        seeds=list(SEEDS),
        epochs=8,
        batch=3072,
        lr=0.001,
        save_every=14,
        controls=[k for k in policy.NAMES if k != "choice"],
        primary="choice",
        comparison="spread",
        secondary=["solo", "choice_blend", "choice_four", "choice_guard"],
        cash_loss_weight=model.WEIGHT,
        downside_weight=model.DOWNSIDE,
        temperature=model.TEMPERATURE,
        capture="A and B, each six new assets and identical BTC/ETH context, calendar 2025-10 through 2026-11 reused. Same dates do not imply independent regimes. No pooling or choosing best group. Monthly windows and disjoint month starts scored separately.",
        method="Auxiliary loss on six synchronized after-cost payoffs versus cash, supervised heads retained. Same split, seeds, selection metric, cost debit, safety, confirmation, reserve and 12h slot. Old direct vs old blend and new direct vs new blend. Main arm is unblended Choice at 12h. Matched fixed 4h and prior 4h recheck on these entries are separate diagnostics. Training weights never size actual tickets.",
        novelty="First observed in study inventory. Availability of complete archive checksums may cause survivor bias.",
        decision_offset=policy.EARLY,
        terminal=policy.FINAL,
        computation="Prefer CUDA for each 14-step block if measured thermal margin, load and free VRAM pass. Otherwise train on CPU, preserve AdamW state and record devices.",
        checks="No promotion. Both panels, base and stress, positive net, ex-best-week net and matched gain ex-strongest week vs peer, spread, solo on both primary and supplemental clocks. No greater than 2% max DD. Primary must have more entries than Spread, >=12 active weeks, >=30 tickets per month with positive month net. Insufficient data fails.",
        sources=[
            "https://github.com/binance/binance-public-data",
            "https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md",
        ],
    )
    check(
        not any(p["permissions"].values())
        and set(p["targets"]).isdisjoint(
            prior["targets"]
            + adapt.validated()[0]["assets"]
            + quality.validated()[0]["assets"]
            + p["train_assets"]
            + previous.validated()[0]["assets"]
            + spread.validated()[0]["assets"]
            + relay.validated()[0]["assets"]
        )
        and all(
            p[k] == prior[k] for k in ("seeds", "epochs", "batch", "lr", "save_every")
        )
        and len(archives._frozen(p)) == 168
        and len(archives.sources(p)) == 196
        and len(set(p["targets"])) == 12,
        "study overlap, data scope or permission mismatch",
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


predict = spread.predict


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
            f"choice16-{lock[:12]}-{seed}",
            identity,
            initial,
            xy,
            select,
            p,
            seed,
        )
        file = f"choice-{seed}.npz"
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
        "cash choice calibration loss",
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
            m["file"] == f"choice-{m['seed']}.npz"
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
            "diagnosis.json",
            "source-checksums.json",
            "protocol.json",
            "test-proof.json",
        )
    ]
    source = extend(p["parent"], "choice16-source", "exitguard16-replay", paths)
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
        "choice16-weights",
        "choice16-source",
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
