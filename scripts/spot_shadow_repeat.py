"""CUDA rerun audit. Never retrain, overwrite the first study, pick a seed, or place an order."""

from __future__ import annotations

import argparse
import json

import numpy as np

from scripts import (
    spot_shadow_data as ds,
    spot_shadow_gpu_score as five,
    spot_shadow_horizon_score as four,
)
from scripts.spot_shadow_attribution import strict, PUBLISHED, FROZEN

ROOT = ds.ROOT / "gpu2"


def same_arrays(path, vectors):
    with np.load(path, allow_pickle=False) as archive:
        ds.check(
            set(archive.files) == set(vectors) and len(archive.files) == len(vectors),
            "missing vector",
        )
        for name, values in vectors.items():
            entry = archive[name]
            ds.check(
                entry.dtype == values.dtype and np.array_equal(entry, values),
                "changed prediction",
            )


def confirm_models(original, retrained, sealed, *, horizon):
    before = strict(original / "model.json", sealed)
    after = json.loads((retrained / "model.json").read_bytes())
    noise = {
        "started",
        "finished",
        "peak_bytes",
        "reserved_bytes",
        "peak_allocated",
        "peak_reserved",
        "telemetry",
        "paused",
        "pauses",
    }
    ds.check(
        set(before) == set(after)
        and before["started"]
        <= before["finished"]
        < after["started"]
        <= after["finished"]
        and ds.encode({k: v for k, v in before.items() if k not in noise})
        == ds.encode({k: v for k, v in after.items() if k not in noise}),
        "different training manifest",
    )
    expected = (
        [("members", 6, "gpu")]
        if horizon
        else [("historical", 3, "tcn"), ("candidate", 6, "gpu")]
    )
    digests = {}
    for group, n, prefix in expected:
        rows = before["members"] if horizon else before[group]["members"]
        ds.check(len(rows) == n, "missing initialization")
        for row in rows:
            filename = row["file"]
            ds.check(
                type(row["seed"]) is int
                and filename == f"{prefix}-{row['seed']}.npz"
                and filename not in digests,
                "repeated or invalid seed",
            )
            for folder in (original, retrained):
                path = folder / filename
                ds.check(
                    not path.is_symlink() and ds.digest(path) == row["sha256"],
                    "weight bytes differ",
                )
            digests[filename] = row["sha256"]
    return dict(
        original=sealed,
        repeat=ds.digest(retrained / "model.json"),
        same_weights=digests,
        elapsed_ms=after["finished"] - after["started"],
        gpu=after["gpu"],
    )


def audit(suffix):
    ds.check(
        suffix.isascii()
        and suffix.isalnum()
        and len(suffix) < 24
        and suffix not in ("ensemble", "six"),
        "provide a separate rerun folder",
    )
    results = {}
    for label, ref, digest in (
        ("five", ROOT / "ensemble", PUBLISHED),
        ("four", ROOT / "four_hour/six", FROZEN),
    ):
        is_four = label == "four"
        retry = ref.parent / suffix
        original = strict(ref / ("report.json" if is_four else "holdout.json"), digest)
        key = "model" if is_four else "trainer"
        evidence = confirm_models(ref, retry, original[key], horizon=is_four)
        if is_four:
            actual, orders, series = four.evaluate(retry)
            ds.check(
                ds.encode(orders) == (ref / "hypothetical.json").read_bytes(),
                "different hypothetical ledger",
            )
            same_arrays(ref / "price_vectors.npz", series)
        else:
            actual, series = five.evaluate(retry)
            same_arrays(ref / "predictions.npz", series)
        ds.check(
            actual[key] == evidence["repeat"]
            and ds.encode({k: v for k, v in actual.items() if k != key})
            == ds.encode({k: v for k, v in original.items() if k != key}),
            "results not reproducible",
        )
        results[label] = dict(evidence, reported_sha=digest, forecasts_equal=True)
    return dict(outcome="same_gpu_replay", independent_evidence=False, records=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="repeat01")
    args = parser.parse_args()
    record = audit(args.folder)
    path = ROOT / args.folder / "replication.json"
    if not path.exists():
        ds.save(path, record)
    ds.check(ds.encode(record) == path.read_bytes(), "changed prior verification")
    print(
        ds.digest(path),
        sum(len(x["same_weights"]) for x in record["records"].values()),
        "weights reproduced, forecasts and four-hour ledger identical",
    )
