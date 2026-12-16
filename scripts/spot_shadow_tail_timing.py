"""Third and final locked quarter: distinguish timing skill from asset selection.

The same-day matched placebo is an ex-post attribution, never a trading input.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_tail as risk
from scripts import spot_shadow_tail_data as data, spot_shadow_tail_equal as equal

ROOT = data.ROOT / "timing"
LOCK = "bd0e57455dd19ef7614e172f341c50ba9e2edd15f51ab7796d0d6e5d79403b32"
ARCHIVES = "82201e894db958f4177cbc192c045ad3ebce3d60c3307ee72b3a5f301d884bb1"


def protocol():
    f = ROOT / "plan.json"
    ds.check(ds.digest(f) == LOCK, "different timing experiment")
    p = json.loads(f.read_bytes())
    earlier = equal.spec()
    ds.check(
        p["method"] == ds.digest(equal.__file__)
        and p["equal"] == equal.PROTOCOL
        and p["q2"] == ds.digest(equal.ROOT / "score.json")
        and p["model"] == earlier["model"]
        and p["assets"] == earlier["assets"]
        and min(p["holdout"]) > max(earlier["holdout"]),
        "wrong predecessor",
    )
    return p


def fetch():
    p = protocol()
    folder = ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(), "archive directory")
    folder.mkdir(exist_ok=True)
    entries = []
    for month in p["holdout"]:
        for asset in p["assets"]:
            url = data.archive_url(asset, month)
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
    ds.check(hashlib.sha256(ds.encode(entries)).hexdigest() == ARCHIVES, "vendor revision")
    data.retain(ROOT / "archives.json", ds.encode(entries))
    print(ds.digest(ROOT / "archives.json"))


def expected(day, asset, quota, selected, hits, focus):
    """Post-hoc only. Hold each day's per-asset warning count fixed within quota K."""
    ds.check(
        len(day) > 0
        and all(v.shape == day.shape for v in (asset, quota, selected, hits, focus))
        and selected.dtype == hits.dtype == focus.dtype == np.bool_,
        "inconsistent matched rows",
    )
    group = np.stack((day, asset, quota), axis=1)
    _, ix = np.unique(group, axis=0, return_inverse=True)
    ix = ix.ravel()
    count = np.bincount(ix)
    alert = np.bincount(ix, weights=selected)
    fraction = (alert / count)[ix]
    # Scores, timestamps and coin preferences are frozen. Only the placebo uses the entire day.
    out = hits * fraction
    out[~focus] = hits[~focus] & selected[~focus]
    return out


def evidence(day, changes):
    keys, idx = np.unique(day, return_inverse=True)
    weights = np.bincount(idx, weights=changes)
    samples = np.random.default_rng(414).choice(weights, (5000, len(keys))).mean(axis=1)
    return dict(
        days=len(keys),
        added=float(weights.sum()),
        mean=float(weights.mean()),
        positive=int((weights > 1e-8).sum()),
        negative=int((weights < -1e-8).sum()),
        bounds=np.quantile(samples, [0.025, 0.975]).tolist(),
        excluding_best=float(weights.sum() - weights.max()),
    )


def policies(scores, flags, assets, rates):
    width = len(assets)
    ds.check(rates.shape == (width,) and len(scores) % width == 0, "asset prior mismatch")
    constant = np.tile(rates, len(scores) // width)
    selected = equal.allocate(scores, flags, assets)
    static = equal.allocate(constant, flags, assets)
    focus = np.array([a not in {"BTCUSDT", "ETHUSDT"} for a in assets])
    counts = np.sum(flags.reshape(-1, width)[:, focus], axis=1)
    return dict(
        selected=selected, static=static, quota=counts.repeat(width), focus=np.tile(focus, len(counts))
    )


def attribution(rows, subset):
    y, first, prior, selected, static, matched, immediate = [
        rows[k][subset]
        for k in ("tail", "first", "rms", "selected", "static", "expected", "instant_expected")
    ]
    result = equal.differences(y, first, prior, selected)
    changed = selected & ~prior
    expected_hits = float(matched.sum())
    result.update(
        static=equal.differences(y, first, static, selected)["rms15"],
        vs_static=int((y & selected).sum()) - int((y & static).sum()),
        expected=expected_hits,
        vs_expected=float((y & selected).sum() - expected_hits),
        first_vs_expected=float((first & selected).sum() - immediate.sum()),
        extra_watch=dict(
            count=int(changed.sum()),
            caught=int((changed & y).sum()),
            false=int((changed & ~y).sum()),
            first=int((first & changed).sum()),
        ),
    )
    return result


def verdict(months, pooled, assets, intervals):
    timing = []
    replace = []
    for m, r in months.items():
        ds.check(r["ranked"]["alerts"] == r["static"]["alerts"] == r["rms15"]["alerts"], "different budgets")
        if r["vs_static"] <= 0 or r["vs_expected"] <= 0:
            timing.append(m + ":weak_attribution")
        if r["delta"] <= 0:
            replace.append(m + ":rms")
    if pooled["first_vs_expected"] < 0:
        timing.append("first_minute")
    for name in ("static", "expected"):
        if intervals[name]["bounds"][0] <= 0:
            timing.append("uncertain:" + name)
    if pooled["ranked"]["first_caught"] <= pooled["rms15"]["first_caught"]:
        replace.append("first_minute_rms")
    for key, entry in assets.items():
        if entry["delta"] < 0:
            replace.append("harm:" + key)
    if pooled["delta"] - max(a["delta"] for a in assets.values()) <= 0:
        replace.append("concentration")
    return dict(
        timing_only=not timing,
        timing_failures=timing,
        consistent_gain=not (replace or timing),
        gain_failures=replace,
        authority="none",
    )


def evaluate():
    p = protocol()
    base = data.plan()
    model, members = risk.load(data.ROOT / "frozen", base)
    manifest = ROOT / "archives.json"
    ds.check(ds.digest(manifest) == ARCHIVES, "unexpected prices")
    entries = {r["url"]: r for r in json.loads(manifest.read_bytes())}
    priors = np.asarray([c["incidence"] for c in model["config"]])
    width = len(p["assets"])
    batches = []
    for month in p["holdout"]:
        closes = []
        for a in p["assets"]:
            url = data.archive_url(a, month)
            closes.append(data.series(ROOT / "public" / url.split("/")[-1], entries[url], month))
        feature = risk.features(np.stack(closes, axis=1), base, month)
        ds.check(
            np.array_equal(feature.asset, np.tile(np.arange(width), len(feature.hit) // width))
            and (np.ptp(feature.minute.reshape(-1, width), axis=1) == 0).all()
            and (np.ptp(feature.day.reshape(-1, width), axis=1) == 0).all(),
            "incomplete cross-section",
        )
        raw = risk.predict(
            members, risk.standardize(feature.x, np.asarray(model["mean"]), np.asarray(model["std"]))
        )
        forecasts = risk.compare(feature, raw, model["config"])
        flags = forecasts["rms15"][1]
        active = policies(raw, flags, p["assets"], priors)
        batches.append(
            dict(
                asset=feature.asset,
                day=feature.day,
                minute=feature.minute,
                tail=feature.hit,
                first=feature.shock,
                raw=raw,
                rms=flags,
                **active,
            )
        )
    rows = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    # Outcome-based evidence is constructed only after all signals are complete. It is never fed back.
    for source, target in (("tail", "expected"), ("first", "instant_expected")):
        rows[target] = expected(
            rows["day"], rows["asset"], rows["quota"], rows["selected"], rows[source], rows["focus"]
        )
    months = {m: attribution(rows, rows["day"] // 100 == int(m.replace("-", ""))) for m in p["holdout"]}
    assets = {sym: attribution(rows, rows["asset"] == i) for i, sym in enumerate(p["assets"])}
    pooled = attribution(rows, np.ones(len(rows["day"]), dtype=bool))
    actual = (rows["tail"] & rows["selected"]).astype(int)
    intervals = {
        k: evidence(rows["day"], actual - v)
        for k, v in (
            ("rms", rows["tail"] & rows["rms"]),
            ("static", rows["tail"] & rows["static"]),
            ("expected", rows["expected"]),
        )
    }
    ds.check(
        all(
            abs(intervals[k]["added"] - pooled[col]) < 1e-6
            for k, col in (("rms", "delta"), ("static", "vs_static"), ("expected", "vs_expected"))
        ),
        "difference mismatch",
    )
    verdicts = verdict(months, pooled, assets, intervals)
    digest = hashlib.sha256()
    for k, col in sorted(rows.items()):
        digest.update(k.encode() + np.ascontiguousarray(col).tobytes())
    return dict(
        protocol=LOCK,
        method=ds.digest(__file__),
        model=p["model"],
        archives=ARCHIVES,
        pooled=pooled,
        monthly=months,
        assets=assets,
        intervals=intervals,
        gate=verdicts,
        logical_rows_sha256=digest.hexdigest(),
    ), rows


def run(operation):
    if operation == "archives":
        fetch()
        return
    summary, rows = evaluate()
    report = ROOT / "score.json"
    ledger = ROOT / "observations.npz"
    if operation == "score":
        with ledger.open("xb") as f:
            np.savez_compressed(f, **rows)
        ds.save(report, summary)
    else:
        ds.check(report.read_bytes() == ds.encode(summary), "changed score")
        with np.load(ledger, allow_pickle=False) as stored:
            ds.check(
                sorted(stored.files) == sorted(rows)
                and all(np.array_equal(stored[k], v) for k, v in rows.items()),
                "changed evidence",
            )
    print(operation, summary["gate"], summary["logical_rows_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["archives", "score", "recheck"])
    args = parser.parse_args()
    run(args.operation)
