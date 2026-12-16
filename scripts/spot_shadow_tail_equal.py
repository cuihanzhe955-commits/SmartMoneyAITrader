"""Pre-registered out-of-time test with exactly the same alarm budget per minute."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_tail as risk, spot_shadow_tail_data as data

ROOT = data.ROOT / "equal"
PROTOCOL = "f27a6f1dae9caca804e70404895717028baaca1c734d407048469d844057d271"
ARCHIVES = "9346e49f00b227590a4c0c24fcae5789e739b4788164405556a07c5f2a714698"


def spec():
    config = ROOT / "plan.json"
    ds.check(ds.digest(config) == PROTOCOL, "equal budget plan changed")
    p = json.loads(config.read_bytes())
    old = data.plan()
    frozen = data.ROOT / "frozen"
    ds.check(
        p["assets"] == old["assets"]
        and p["parent"] == data.LOCK
        and p["evidence"] == ds.digest(frozen / "score.json")
        and p["model"] == ds.digest(frozen / "model.json")
        and min(p["holdout"]) > max(old["blind"]),
        "incorrect ordering or updated result",
    )
    return p


def fetch():
    p = spec()
    folder = ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(), "archive directory")
    folder.mkdir(exist_ok=True)
    entries = []
    for m in p["holdout"]:
        for a in p["assets"]:
            url = data.archive_url(a, m)
            name = url.split("/")[-1]
            path = folder / name
            seal = folder / (name + ".CHECKSUM")
            ds.check(not path.is_symlink() and not seal.is_symlink(), "redirected archive")
            raw = seal.read_bytes() if seal.is_file() else data.public(url + ".CHECKSUM", 512)
            sha = data.checksum(raw, name)
            blob = path.read_bytes() if path.is_file() else data.public(url, 8_000_000)
            ds.check(hashlib.sha256(blob).hexdigest() == sha, "public SHA mismatch")
            data.retain(path, blob)
            data.retain(seal, raw)
            entries.append(dict(url=url, sha256=sha, bytes=len(blob)))
            print(name, sha[:12], flush=True)
    ds.check(hashlib.sha256(ds.encode(entries)).hexdigest() == ARCHIVES, "official vendor revision")
    data.retain(ROOT / "archives.json", ds.encode(entries))
    print(ds.digest(ROOT / "archives.json"))


def allocate(scores, flags, assets):
    """Calendar and labels are invisible to this policy. It only ranks one closed snapshot at a time."""
    width = len(assets)
    ds.check(
        width >= 3 and len(set(assets)) == width and {"BTCUSDT", "ETHUSDT"} <= set(assets),
        "bad alarm universe",
    )
    ds.check(
        scores.ndim == flags.ndim == 1
        and len(scores) == len(flags) > 0
        and len(scores) % width == 0
        and np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all()
        and flags.dtype == np.bool_,
        "bad alarm input",
    )
    baseline = flags.reshape(-1, width)
    free = np.asarray([s not in {"BTCUSDT", "ETHUSDT"} for s in assets])
    quota = baseline[:, free].sum(axis=1)
    rank = np.argsort(-scores.reshape(-1, width)[:, free], axis=1, kind="stable")
    positions = np.argsort(rank, axis=1)
    output = baseline.copy()
    output[:, free] = positions < quota[:, None]
    ds.check(
        np.array_equal(output.sum(axis=1), baseline.sum(axis=1))
        and np.array_equal(output[:, ~free], baseline[:, ~free]),
        "alarm budget mismatch",
    )
    return output.ravel()


def differences(y, first, base, selected):
    ds.check(
        all(a.shape == y.shape and a.dtype == np.bool_ for a in (y, first, base, selected))
        and not np.any(first & ~y),
        "confusion matrix mismatch",
    )
    added = selected & ~base
    removed = base & ~selected

    def describe(mask):
        hits = int((mask & y).sum())
        return dict(
            alerts=int(mask.sum()),
            caught=hits,
            fp=int(mask.sum()) - hits,
            first_caught=int((mask & first).sum()),
            precision=hits / int(mask.sum()) if mask.any() else None,
            recall=hits / int(y.sum()) if y.any() else None,
            fpr=int((mask & ~y).sum()) / int((~y).sum()) if (~y).any() else None,
        )

    return dict(
        n=len(y),
        hits=int(y.sum()),
        first=int(first.sum()),
        rms15=describe(base),
        ranked=describe(selected),
        gained=int((added & y).sum()),
        lost=int((removed & y).sum()),
        changed_to=int(added.sum()),
        changed_from=int(removed.sum()),
        delta=int((added & y).sum()) - int((removed & y).sum()),
    )


def daily(changes, days):
    keys, idx = np.unique(days, return_inverse=True)
    deltas = np.bincount(idx, weights=changes)
    ds.check(len(keys) > 0 and np.isfinite(deltas).all(), "empty daily sample")
    replicates = np.random.default_rng(414).choice(deltas, (5000, len(keys))).mean(axis=1)
    return dict(
        days=len(keys),
        mean=float(deltas.mean()),
        added=int(deltas.sum()),
        positive=int((deltas > 0).sum()),
        tied=int((deltas == 0).sum()),
        negative=int((deltas < 0).sum()),
        best_date=int(keys[deltas.argmax()]),
        best=int(deltas.max()),
        worst=int(deltas.min()),
        worst_date=int(keys[deltas.argmin()]),
        ex_best=int(deltas.sum() - deltas.max()),
        bounds=np.quantile(replicates, [0.025, 0.975]).tolist(),
    )


def verdict(monthly, pooled, days):
    failures = []
    ds.check(
        sum(v["delta"] for v in monthly.values()) == pooled["delta"] == days["added"],
        "hit counts do not reconcile",
    )
    for month, summary in monthly.items():
        if summary["hits"] < 50 or summary["delta"] <= 0:
            failures.append(month + ":missed_month")
        if summary["ranked"]["alerts"] != summary["rms15"]["alerts"]:
            failures.append(month + ":quota")
    if pooled["ranked"]["first_caught"] < pooled["rms15"]["first_caught"]:
        failures.append("first_minute")
    if days["ex_best"] <= 0:
        failures.append("dominated_by_one_day")
    if days["bounds"][0] <= 0:
        failures.append("uncertain_benefit")
    return dict(ranking_only=not failures, failed=failures, authority="none")


def load_month(month, assets, files):
    values = []
    for sym in assets:
        url = data.archive_url(sym, month)
        entry = files[url]
        values.append(data.series(ROOT / "public" / url.split("/")[-1], entry, month))
    return np.stack(values, axis=1)


def evaluate():
    p = spec()
    protocol = data.plan()
    manifest = ROOT / "archives.json"
    ds.check(ds.digest(manifest) == ARCHIVES, "equal-budget archive mismatch")
    files = {k["url"]: k for k in json.loads(manifest.read_bytes())}
    model, members = risk.load(data.ROOT / "frozen", protocol)
    width = len(p["assets"])
    batches = []
    for month in p["holdout"]:
        state = risk.features(load_month(month, p["assets"], files), protocol, month)
        ds.check(
            np.array_equal(state.asset, np.tile(np.arange(width), len(state.hit) // width))
            and (np.ptp(state.minute.reshape(-1, width), axis=1) == 0).all()
            and (np.ptp(state.day.reshape(-1, width), axis=1) == 0).all(),
            "misaligned cohort",
        )
        score = risk.predict(
            members, risk.standardize(state.x, np.asarray(model["mean"]), np.asarray(model["std"]))
        )
        forecast = risk.compare(state, score, model["config"])
        vol, prior, _ = forecast["rms15"]
        ai, _, _ = forecast["neural"]
        ranked = allocate(score, prior, p["assets"])
        batches.append(
            dict(
                asset=state.asset,
                day=state.day,
                minute=state.minute,
                tail=state.hit,
                first=state.shock,
                raw=score,
                rms=prior,
                selected=ranked,
                vol_p=vol,
                ai_p=ai,
            )
        )
    ledger = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}

    def analyze(mask):
        return differences(*(ledger[x][mask] for x in ("tail", "first", "rms", "selected")))

    monthly = {month: analyze(ledger["day"] // 100 == int(month.replace("-", ""))) for month in p["holdout"]}
    by_asset = {k: analyze(ledger["asset"] == i) for i, k in enumerate(p["assets"])}
    pooled = analyze(np.ones(len(ledger["day"]), dtype=bool))
    ds.check(
        pooled["gained"] - pooled["lost"] == sum(s["delta"] for s in by_asset.values())
        and all(by_asset[k]["changed_to"] + by_asset[k]["changed_from"] == 0 for k in ("BTCUSDT", "ETHUSDT")),
        "unexpected reallocations",
    )
    changes = (ledger["selected"].astype(int) - ledger["rms"].astype(int)) * ledger["tail"]
    day_comparison = daily(changes, ledger["day"])
    paired = risk.paired_days(ledger["tail"], ledger["ai_p"], ledger["vol_p"], ledger["day"])
    gate = verdict(monthly, pooled, day_comparison)
    best = max(by_asset, key=lambda a: by_asset[a]["delta"])
    digest = hashlib.sha256()
    for k, v in sorted(ledger.items()):
        digest.update(k.encode() + np.ascontiguousarray(v).tobytes())
    return dict(
        protocol=PROTOCOL,
        archives=ARCHIVES,
        policy=ds.digest(__file__),
        model=p["model"],
        pooled=pooled,
        monthly=monthly,
        assets=by_asset,
        rounds=pooled["n"] // width,
        best_asset=best,
        excluding_best_asset=pooled["delta"] - by_asset[best]["delta"],
        daily=day_comparison,
        probability_brier=paired,
        gate=gate,
        logical_rows_sha256=digest.hexdigest(),
    ), ledger


def run(operation):
    if operation == "archives":
        fetch()
        return
    report, rows = evaluate()
    result = ROOT / "score.json"
    panel = ROOT / "observations.npz"
    if operation == "score":
        with panel.open("xb") as fp:
            np.savez_compressed(fp, **rows)
        ds.save(result, report)
    else:
        ds.check(result.read_bytes() == ds.encode(report), "score mismatch")
        with np.load(panel, allow_pickle=False) as stored:
            ds.check(
                sorted(stored.files) == sorted(rows)
                and all(np.array_equal(stored[k], v) for k, v in rows.items()),
                "rows changed",
            )
    print(operation, report["gate"], report["logical_rows_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["archives", "score", "recheck"])
    args = parser.parse_args()
    run(args.operation)
