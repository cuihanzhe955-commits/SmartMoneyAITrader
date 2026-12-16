"""Causal inputs for the additional offline GPU experiment. No interaction with the desk."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_tail_data as archive
from scripts import spot_shadow_tail_equal as equal, spot_shadow_tail_timing as timing

ROOT = ds.ROOT / "gpu2"
PROTOCOL = "8857ba10650a8bdea2bc5a7f1d8c2da05d05d4368d2ba8d6a0ee27d65e635291"
TEST = "aa5cb507a543f1bace844a99142170dba6d8425e396d49e5cbc0fde831efd8ae"
SPANS = (1, 2, 3, 5, 10, 15, 30, 60)


def plan():
    ds.check(ds.digest(ROOT / "protocol.json") == PROTOCOL, "GPU experiment changed")
    p = json.loads((ROOT / "protocol.json").read_bytes())
    m = p["train"] + p["validation"] + p["blind"]
    ds.check(
        m == sorted(set(m))
        and len(p["assets"]) == 8
        and p["frozen_primary"] == ds.digest(ds.ROOT / "evaluation-locked.json"),
        "invalid temporal split",
    )
    return p


def fetch():
    spec = plan()
    folder = ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(), "archive path")
    folder.mkdir(exist_ok=True)
    entries = []
    for month in spec["blind"]:
        for asset in spec["assets"]:
            url = archive.archive_url(asset, month)
            name = url.split("/")[-1]
            path = folder / name
            seal = folder / (name + ".CHECKSUM")
            ds.check(not path.is_symlink() and not seal.is_symlink(), "archive link")
            raw = seal.read_bytes() if seal.is_file() else archive.public(url + ".CHECKSUM", 512)
            digest = archive.checksum(raw, name)
            content = path.read_bytes() if path.exists() else archive.public(url, 8_000_000)
            ds.check(hashlib.sha256(content).hexdigest() == digest, "archive checksum")
            archive.retain(path, content)
            archive.retain(seal, raw)
            entries.append(dict(url=url, bytes=len(content), sha256=digest))
            print(name, len(content), digest[:12], flush=True)
    ds.check(hashlib.sha256(ds.encode(entries)).hexdigest() == TEST, "different public snapshot")
    archive.retain(ROOT / "archives.json", ds.encode(entries))
    print(ds.digest(ROOT / "archives.json"))


def prices(month, spec):
    old = archive.plan()
    if month in old["train"] + old["cal"] + old["blind"]:
        ds.check(spec["assets"] == old["assets"], "asset order changed")
        return archive.panel(month, old)
    if month in equal.spec()["holdout"]:
        folder, checksum = equal.ROOT, equal.ARCHIVES
    elif month in timing.protocol()["holdout"]:
        folder, checksum = timing.ROOT, timing.ARCHIVES
    else:
        ds.check(month in spec["blind"], "unexpected period")
        folder, checksum = ROOT, TEST
    manifest = folder / "archives.json"
    ds.check(ds.digest(manifest) == checksum, "changed price revision")
    by_url = {q["url"]: q for q in json.loads(manifest.read_bytes())}
    bars = []
    for sym in spec["assets"]:
        url = archive.archive_url(sym, month)
        bars.append(archive.series(folder / "public" / url.split("/")[-1], by_url[url], month))
    return np.stack(bars, axis=1)


def panel(bars, assets, step=1):
    """Only own through t and BTC/ETH through t-1. There is no future normalizer."""
    ds.check(
        len(bars) >= 68
        and bars.shape[1] == len(assets)
        and len(set(assets)) == len(assets)
        and np.isfinite(bars).all()
        and (bars > 0).all()
        and step in {1, 5},
        "bad market panel",
    )
    t = np.arange(61, len(bars) - 6, step)
    close = bars[t]
    logs = np.log(bars)
    moves = np.diff(logs, axis=0) * 1e4
    c2 = np.vstack([np.zeros(len(assets)), np.cumsum(moves**2, axis=0)])
    neg = np.vstack([np.zeros(len(assets)), np.cumsum(np.minimum(moves, 0) ** 2, axis=0)])
    own = np.sqrt(np.maximum(0, (c2[t] - c2[t - 60]) / 60))
    scale = np.sqrt(25 + 5 * own**2).clip(5, 120)
    peer_vol = np.sqrt(np.maximum(0, (c2[t - 1] - c2[t - 61]) / 60))
    past = close / bars[t - 5] - 1
    fields = []
    for n in SPANS:
        gain = (logs[t] - logs[t - n]) * 1e4
        vol = np.sqrt(np.maximum(0, (c2[t] - c2[t - n]) / n))
        down = np.sqrt(np.maximum(0, (neg[t] - neg[t - n]) / n))
        denom = np.sqrt(n) * (own + 1)
        norms = gain / denom
        fields.extend([norms, np.log1p(vol) / 3, down / (own + 1)])
        for sym in ("BTCUSDT", "ETHUSDT"):
            i = assets.index(sym)
            ref = (logs[t - 1, i] - logs[t - n - 1, i]) * 1e4 / (np.sqrt(n) * (peer_vol[:, i] + 1))
            fields.extend([np.broadcast_to(ref[:, None], gain.shape), norms - ref[:, None]])
        fields.append(vol / (own + 1))
    x = np.stack(fields, axis=2).clip(-8, 8).astype(np.float32)
    y = (bars[t + 5] / close - 1) * 1e4
    path_min = np.minimum.reduce([bars[t + i] for i in range(1, 6)])
    path = path_min <= close * 0.995
    delayed = bars[t + 6] / bars[t + 1] - 1
    # Full precision reference for outcomes, float32 for training only.
    return dict(
        x=x.reshape(len(t) * len(assets), -1),
        scale=scale.ravel(),
        target=y.ravel(),
        drop=path.ravel(),
        next_return=delayed.ravel(),
        reversal=-past.ravel(),
        minute=t.repeat(len(assets)),
    )


def prepare():
    p = plan()
    folder = ROOT / "train_input"
    folder.mkdir(exist_ok=False)
    meta = {"protocol": PROTOCOL, "builder": ds.digest(__file__), "months": {}}
    for month in p["train"] + p["validation"]:
        folder_out = folder / (month + ".npy")
        data = panel(prices(month, p), p["assets"], 1 if month in p["train"] else 5)
        train = np.column_stack([data["x"], data["scale"], data["target"], data["drop"]]).astype(np.float32)
        ds.check(np.isfinite(train).all() and train.shape[1] == 67, "batch shape")
        with folder_out.open("xb") as f:
            np.save(f, train, allow_pickle=False)
        meta["months"][month] = dict(n=len(train), sha256=ds.digest(folder_out))
        print(month, len(train), flush=True)
    ds.save(folder / "receipt.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["archives", "prepare"])
    cmd = parser.parse_args()
    if cmd.phase == "archives":
        fetch()
    else:
        prepare()
