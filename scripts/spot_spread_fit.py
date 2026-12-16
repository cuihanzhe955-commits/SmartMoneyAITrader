"""Freeze a new cross-asset cohort. No candle download before immutable model export."""

from datetime import UTC, datetime
from pathlib import Path

from artifacts.dec16_paced_v1 import fit as previous
from scripts import spot_clock_job as clock
from scripts import spot_model_store as store
from scripts import spot_spread_archives as archives
from scripts import spot_spread_day as day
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
            *Path("scripts").glob("spot_spread_*.py"),
            *Path("tests").glob("test_spot_spread_*.py"),
            Path("tests/spot_spread_training_check.py"),
        ]
    )
    return {f.as_posix(): store.digest(store.safe_path(f)) for f in paths}


def parent():
    prior, spec = previous.validated()
    r = read(clock.ROOT / "verified.json")
    clock.verify(read(clock.ROOT / "protocol.json"))
    check(
        r["result"] == store.digest(clock.ROOT / "result.json")
        and r["parent"] == read(previous.ROOT / "research-receipt.json")["receipt"]
        and not r["promotion"]
        and r["execution"] == "none"
        and read(ROOT / "diagnosis.json")["source"] == r["result"]
        and read(ROOT / "diagnosis.json")["forecast_hash"]
        == store.digest(previous.ROOT / "forecasts.npz"),
        "unexpected clock or tide parent",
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
        "spread offline regression missing",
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
        recent_decisions_utc=["2026-12-15T12:00:00+00:00", "2026-12-15T16:00:00+00:00"],
        seeds=list(SEEDS),
        epochs=8,
        batch=3072,
        lr=0.001,
        save_every=14,
        controls=["peer", "tide", "router"],
        primary="spread",
        secondary=["support", "spread_raw"],
        capture="14 reused months with six new targets; two later UTC clocks as separate diagnostic",
        method="Use only matured labels. Apply existing masks and reserve after blending equal gross forecasts from the router and the new model; rank eligible alternatives by expected relative return minus 300 bp times deep net loss probability. A lone candidate needs positive predicted mean and majority probability above one half in the other five.",
        computation="Prefer CUDA for each 14-step block if measured thermal margin, load and free VRAM pass. Otherwise train on CPU, preserve AdamW state and record devices.",
        checks="Strictly positive normal, stress and ex-best-week net, max DD <=2%, >=30 tickets per month, >=12 active weeks, positive paired gain excluding best difference week and better market direction and MAE than router. Never promote automatically.",
        sources=[
            "https://github.com/binance/binance-public-data",
            "https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md",
        ],
    )
    check(
        not any(p["permissions"].values())
        and set(p["targets"]).isdisjoint(prior["assets"] + p["train_assets"])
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


def predict(torch, network, x):
    return model.decode([train.patch.predict(torch, net, x) for net in network])


def fit(torch, p, source):
    _, parent_spec, _ = parent()
    data, stats = previous.data.matrix(p, parent_spec["data"]["norm"])
    check(stats == parent_spec["data"], "historical training split changed")
    store.publish_file(ROOT / "dataset.json", data=store.encode(stats))
    disks = previous.base.parent.bk.open_pair()
    check(disks[0].root.drive != disks[1].root.drive, "not independent backup volumes")
    x, _, y, *_ = data["fit"]
    xy = (x, model.labels(y))
    select = (data["select"][0], data["select"][2])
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
            f"spread16-{lock[:12]}-{seed}",
            identity,
            initial,
            xy,
            select,
            p,
            seed,
        )
        file = f"spread-{seed}.npz"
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
    spec["calibration"] = model.metrics(forecast, data["calibrate"][2])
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
            m["file"] == f"spread-{m['seed']}.npz"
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
    source = extend(p["parent"], "spread16-source", "clock16-review", paths)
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
        "spread16-weights",
        "spread16-source",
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
