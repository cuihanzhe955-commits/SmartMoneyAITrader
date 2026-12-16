"""Freeze a new cross-asset cohort. No candle download before immutable model export."""

from datetime import UTC, datetime
from pathlib import Path

from artifacts.dec16_paced_v1 import fit as previous
from scripts import spot_clock_job as clock
from scripts import spot_model_store as store
from scripts import spot_relay_archives as archives
from scripts import spot_relay_day as day
from scripts import spot_relay_policy as policy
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
            *Path("scripts").glob("spot_relay_*.py"),
            *Path("tests").glob("test_spot_relay_*.py"),
        ]
    )
    return {f.as_posix(): store.digest(store.safe_path(f)) for f in paths}


def parent():
    prior, spec = spread.validated()
    for prefix in ("", "day-"):
        r = read(spread.ROOT / (prefix + "verified.json"))
        check(
            r["result"] == store.digest(spread.ROOT / (prefix + "result.json"))
            and r["verified"]
            and r["execution"] == "none"
            and not r["promotion"]
            and r["diagnostic_only"] == bool(prefix),
            "unverified parent",
        )
    info = read(ROOT / "diagnosis.json")
    check(
        info["source"] == store.digest(spread.ROOT / "result.json")
        and info["forecast_hash"] == store.digest(spread.ROOT / "forecasts.npz")
        and info["exploratory"]
        and info["execution"] == "none",
        "unverified diagnosis",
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
        "relay offline regression missing",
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
        recent_start_ms=day.START,
        recent_minutes=day.MINUTES,
        recent_decisions_utc=["2026-12-15T20:00:00+00:00"],
        seeds=list(SEEDS),
        epochs=8,
        batch=3072,
        lr=0.001,
        save_every=14,
        controls=[
            "peer",
            "tide",
            "router",
            "support",
            "spread_raw",
            "spread",
            "rank_only",
        ],
        primary="relay",
        comparison="peer",
        capture="Six new instruments over 14 reused months. One additional later UTC decision, tabulated separately.",
        method="Match Peer eligibility, budget, entry and exit to the minute. Rank-only uses unchanged Spread ranks. Relay uses Spread architecture, original seeds and initial weights with training and selection targets reduced by 25% of the adverse excursion beyond terminal losses. Rank by relative utility minus 300 bp times predicted probability of utility below -300 bp after cost. Actual P&L always uses unadjusted market prices. No change to the entry model.",
        rejected_metadata={
            "ICXUSDT": "2026-11 official checksum unavailable (HTTP 404); chose SUI before prices or scores"
        },
        novelty="No prior ticker match among sampled project paths, scripts, tests, docs and local plans. Dates overlap and were not independently sampled.",
        computation="Prefer CUDA for each 14-step block if measured thermal margin, load and free VRAM pass. Otherwise train on CPU, preserve AdamW state and record devices.",
        checks="Base and stress net positive, also excluding each best week. DD <=2%, >=12 active weeks and >=30 trades with positive net each month. Beat all controls overall, positive paired advantage over Peer and rank-only even excluding best difference week; identical capital and clock to Peer. Keep prior forecast/coverage checks vs Router. No promotion.",
        sources=[
            "https://github.com/binance/binance-public-data",
            "https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md",
        ],
    )
    check(
        not any(p["permissions"].values())
        and set(p["targets"]).isdisjoint(
            prior["assets"] + p["train_assets"] + previous.validated()[0]["assets"]
        )
        and all(
            p[k] == prior[k] for k in ("seeds", "epochs", "batch", "lr", "save_every")
        )
        and len(archives._frozen(p)) == 84
        and len(archives.sources(p)) == 112
        and day.ASSETS == archives.ASSETS,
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
    _, spread_spec, _ = parent()
    check(
        [m["initial"] for m in spread_spec["members"]]
        == [m["sha256"] for m in parent_spec["members"]],
        "different initial weights",
    )
    data, stats = previous.data.matrix(p, parent_spec["data"]["norm"])
    check(stats == parent_spec["data"], "historical training split changed")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    disks = previous.base.parent.bk.open_pair()
    check(disks[0].root.drive != disks[1].root.drive, "not independent backup volumes")

    def objective(part):
        return policy.utility(data[part][2], data[part][3])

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
            f"relay16-{lock[:12]}-{seed}",
            identity,
            initial,
            xy,
            select,
            p,
            seed,
        )
        file = f"relay-{seed}.npz"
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
    spec["utility_calibration"] = model.metrics(forecast, objective("calibrate"))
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
            m["file"] == f"relay-{m['seed']}.npz"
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
    source = extend(p["parent"], "relay16-source", "spread16-recent", paths)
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
        "relay16-weights",
        "relay16-source",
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
