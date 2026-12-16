"""Exploratory historical cross-check only. Never refit, select or promote from these results."""

import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts import spot_edge_archives as q1
from scripts import spot_edge_guard_archive as q2
from scripts import spot_model_store as store
from scripts import spot_patch_archives as a
from scripts import spot_patch_eval as ev

check = store.require
FROZEN = [
    "e3180930e41c0cbb48356569483f0641af477975b464305d0499632d6cd0adf2",
    "f4e1775af99667bd1f28d1fde2c3c4e35805b957c18b63f299e7da5d9ec0d736",
    "221962efb7adc1dab6b7f5f0a217860d8217d58ecab9b9eaa5a38846b1b6a0cd",
]


def week_stats(v):
    """Diagnostic delete-one-week range for the paired raw MAE difference, not an IID interval."""
    mask = v["eligible"]
    diff = (np.abs(v["ssl_raw"] - v["truth"]) - np.abs(v["scratch_raw"] - v["truth"]))[mask]
    week = np.array(
        [datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%G-W%V") for t in v["timestamp"][mask]]
    )
    keys = np.unique(week)
    series = [float(diff[week != w].mean()) for w in keys]
    return {
        "weeks": len(keys),
        "difference_bp": float(diff.mean()),
        "lower": min(series),
        "upper": max(series),
        "beneficial_weeks": int(sum(diff[week == w].mean() < 0 for w in keys)),
    }


def paired(v):
    a1 = v["scratch_flag"]
    b1 = v["ssl_flag"]
    old = v["old_flag"]
    check(not ((a1 | b1) & ~old).any(), "unexpected expansion")
    result = {}
    masks = {
        "both": a1 & b1,
        "ssl_only": b1 & ~a1,
        "direct_only": a1 & ~b1,
        "neither": old & ~(a1 | b1),
        "vetoed": old & ~b1,
    }
    for key, mask in masks.items():
        cash = ev.tr.after_cost(v["truth"][mask], ev.tr.SLIP) * ev.score.books.TICKET / 1e4
        result[key] = {"count": len(cash), "net": float(cash.sum()), "wins": int((cash > 0).sum())}
    return result


def old_months(torch, p, spec, nets, quarter):
    index, repo, files, locate = quarter
    rule = repo.plan()
    check(
        rule["assets"] == p["assets"]
        and set(rule["holdout"]).isdisjoint(p["fit"] + p["calibration"] + p["holdout"]),
        "different mapping or overlapping use",
    )
    recorded = repo.ROOT / "holdout"
    check(store.digest(recorded / "result.json") == FROZEN[index], "historical result changed")
    book = a.fa.read(recorded / "result.json")
    check(
        store.digest(recorded / "forecasts.npz") == book["forecasts"]
        and store.digest(repo.ROOT / "archives.json") == book["input"]["archives"],
        "old forecasts or archives changed",
    )
    inventory = {r["url"]: r for r in files["files"]}
    with np.load(recorded / "forecasts.npz", allow_pickle=False) as f:
        # Only inputs for the frozen veto and sample index, no realized outcomes.
        cache = {
            k: f[k]
            for k in (
                "timestamp",
                "eligible",
                "old_flag",
                "old_pred",
                "old_up",
                "old_loss",
                "old_sd",
                "old_net",
            )
        }
    for m in rule["holdout"]:
        a.ds.yield_for_desk()
        series = []
        for asset in p["assets"]:
            url = a.ds.archive.archive_url(asset, m)
            path = locate(url)
            a.fa.verify(path, inventory[url])
            with zipfile.ZipFile(path) as archive:
                files = archive.infolist()
                check(
                    len(files) == 1
                    and files[0].filename == path.stem + ".csv"
                    and files[0].file_size <= 18000000,
                    "unexpected historical K-line archive",
                )
                with archive.open(files[0]) as src:
                    series.append(ev.data.candle(np.loadtxt(src, delimiter=",", comments=None), m))
        bars, tape = [np.stack(s, axis=1) for s in zip(*series, strict=True)]
        origin = ev.data.d.rd.start(m)
        stamps = cache["timestamp"]
        use = (stamps >= origin) & (stamps < origin + len(bars) * 60000)
        v = {k: x[use] for k, x in cache.items()}
        ts = v["timestamp"][::8]
        t = (ts - origin) // 60000 - 1
        check(
            np.array_equal(ts.repeat(8), v["timestamp"])
            and np.array_equal(t, np.arange(1679, len(bars) - 241, 240)),
            "missing historical rows or index mismatch",
        )
        x = ev.features.normalize(ev.features.patches(bars, tape, t), spec["data"]["norm"])
        for role, members in nets.items():
            raw = ev.model.decode([ev.model.predict(torch, member, x) for member in members])
            ev.attach(v, role, raw, spec["correction"][role]["bias_bp"])
        paths = ev.data.realize(bars, t, ts, v)
        batch = (ts, paths, v, ("old", "scratch", "ssl"))
        new = ev.score.analyze(batch, p["assets"])
        for level in ev.score.LEVELS:
            check(
                new["old"]["books"]["signal"][level] == book["monthly"][m]["old"]["books"]["signal"][level],
                "original ledger not reproduced",
            )
        yield batch


def run():
    import torch

    torch.set_num_threads(1)
    p = a.plan()
    spec = ev.train.validated()
    nets = ev.load_pair(torch, spec)
    extra = {}
    for key, package in [
        ("2024-Q1", (0, q1, q1.verified(), q1.file_for)),
        ("2024-Q2", (1, q2, q2.verify(), q2.path_for)),
    ]:
        batch = ev.score.ev.pool(list(old_months(torch, p, spec, nets, package)))
        stats = ev.score.analyze(batch, p["assets"])
        extra[key] = {
            "ledger": {k: x["books"]["signal"] for k, x in stats.items()},
            "attribution": paired(batch[2]),
            "diagnostic": ev.diagnostic(batch),
            "sensitivity": week_stats(batch[2]),
        }
        print("retrospective ledger matched", key, flush=True)
    folder = a.ROOT / "holdout"
    check(
        store.digest(folder / "result.json") == FROZEN[2]
        and store.digest(folder / "forecasts.npz") == a.fa.read(folder / "result.json")["forecasts"],
        "third quarter changed",
    )
    with np.load(folder / "forecasts.npz", allow_pickle=False) as f:
        v = dict(f)
    study = {
        "source_results": FROZEN,
        "posthoc": True,
        "no_refit": True,
        "extra": extra,
        "third_quarter": {"sensitivity": week_stats(v), "attribution": paired(v)},
        "evaluator": store.digest(Path(__file__)),
    }
    store.publish_file(a.ROOT / "reports/paired-audit.json", data=store.encode(study))
    print("matched comparison ok")


if __name__ == "__main__":
    run()
