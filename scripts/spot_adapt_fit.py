"""Freeze a new cross-asset cohort. No candle download before immutable model export."""

from datetime import UTC, datetime
from pathlib import Path

from artifacts.dec16_paced_v1 import fit as previous
from scripts import spot_adapt_archives as archives
from scripts import spot_adapt_policy as policy
from scripts import spot_clock_job as clock
from scripts import spot_model_store as store
from scripts import spot_quality_fit as quality
from scripts import spot_relay_fit as relay
from scripts import spot_spread_fit as spread
from scripts import spot_spread_model as model
from scripts import spot_spread_train as train

ROOT = archives.ROOT
OUT = ROOT / "models"
check = store.require
read = clock.read
SEEDS = (40501, 40507, 40513)


def code():
    paths = sorted(
        [
            *Path("scripts").glob("spot_adapt_*.py"),
            *Path("tests").glob("test_spot_adapt_*.py"),
        ]
    )
    return {f.as_posix(): store.digest(store.safe_path(f)) for f in paths}


def parent():
    prior, spec = quality.validated()
    r = read(quality.ROOT / "verified.json")
    info = read(ROOT / "diagnosis.json")
    check(
        r["verified"]
        and r["execution"] == "none"
        and not r["promotion"]
        and not r["diagnostic_only"]
        and r["result"] == store.digest(quality.ROOT / "result.json")
        and r["boundary"] == store.digest(quality.ROOT / "boundary.json")
        and info["source"] == r["result"]
        and info["forecast_hash"] == store.digest(quality.ROOT / "forecasts.npz")
        and info["exploratory"]
        and info["execution"] == "none",
        "unverified quality study",
    )
    return prior, spec, r["receipt"]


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
        "adapt offline regression missing",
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
        assets=list(archives.ASSETS),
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
        controls=list(policy.NAMES[:-1]),
        primary="adapt",
        comparison="relay",
        capture="New instruments on reused October 2025 through November 2026 calendar. An extra 16 clocks per month from month 2, with price paths disjoint from the ordinary monthly test, reported separately. Not a new market cycle.",
        method="All new variants can only remove a prior Quality trade. Use the strictly prior 28 calendar days of 4h forecasts (min 42), never the current row. Rolling: use old member median below its own trailing lower quartile capped at zero and negative own proxy. Relative: same old members but apply lower quartile to chosen coin minus its group median instead. Adapt: same relative rule on members trained to predict 250 times realized round-trip net / 12h volatility scale from the closed 24h prefix, clipped at +/-1250. Require strictly negative own score and relative shortfall for >=2 of 3 members. No holdout threshold search or new entries.",
        history_ms=policy.WINDOW,
        min_observations=policy.MIN_HISTORY,
        normalization_unit=policy.UNIT,
        clip=policy.LIMIT,
        novelty="No earlier match among scanned file paths, source, test, docs and study plans for the six new USDT targets. Eligibility based on available records can bias results.",
        computation="Prefer CUDA for each 14-step block if measured thermal margin, load and free VRAM pass. Otherwise train on CPU, preserve AdamW state and record devices.",
        checks="No deployment. Retain at least 70% of parent tickets. Positive base and stressed net and net ex-best week, max DD 2%, 12 active weeks; >=30 tickets and positive net per month. Beat controls and positive paired gain excluding strongest gain week vs Relay, Peer and Quality. Require positive gain after removing strongest delta week vs Relative to distinguish retraining from recalibration. Require positive supplementary net and gain after costs and exclusion of best week separately. Preserve market quality and coverage checks vs router.",
        sources=[
            "https://github.com/binance/binance-public-data",
            "https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md",
        ],
    )
    check(
        not any(p["permissions"].values())
        and set(p["targets"]).isdisjoint(
            prior["assets"]
            + p["train_assets"]
            + previous.validated()[0]["assets"]
            + spread.validated()[0]["assets"]
            + relay.validated()[0]["assets"]
        )
        and all(
            p[k] == prior[k] for k in ("seeds", "epochs", "batch", "lr", "save_every")
        )
        and len(archives._frozen(p)) == 84
        and len(archives.sources(p)) == 112
        and len(set(p["targets"])) == 6,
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
    check(stats == parent_spec["data"], "historical training split changed")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    disks = previous.base.parent.bk.open_pair()
    check(disks[0].root.drive != disks[1].root.drive, "not independent backup volumes")

    def objective(part):
        return policy.objective(data[part][2], data[part][1])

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
        params, info = train.train(
            torch,
            disks,
            f"adapt16-{lock[:12]}-{seed}",
            identity,
            initial,
            xy,
            select,
            p,
            seed,
        )
        file = f"adapt-{seed}.npz"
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
    spec["normalized_target_metrics"] = model.metrics(forecast, objective("calibrate"))
    spec["score_unit"] = "normalized score, not bps of realizable return"
    print(
        "scaled calibration loss",
        spec["normalized_target_metrics"]["score"],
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
            m["file"] == f"adapt-{m['seed']}.npz"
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
    source = extend(p["parent"], "adapt16-source", "quality16-replay", paths)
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
        "adapt16-weights",
        "adapt16-source",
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
