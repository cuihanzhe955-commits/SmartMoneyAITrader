"""Fifteen-minute feature spacing, fixed four-hour horizon. The reserve is never used in fitting."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_gpu_data as gd, spot_shadow_tail_data as archive

ROOT = gd.ROOT / "four_hour"
LOCK = "a2b9c2e8790f9b0abc8a748aa7e4bbd4b9eb485b3c6a83bee3a934a4b616c911"
TEST = "15378be3a8a8d2ef5030eda36652b18478ee5b5b92da9989a518820749a15d30"
NOTE = "4525098905e359771d6316b5b205d1a723d4c2dedfdb654b848721fde32e4833"


def plan():
    path = ROOT / "plan.json"
    ds.check(ds.digest(path) == LOCK and ds.digest(ROOT / "clarification.json") == NOTE, "horizon commitment")
    p = json.loads(path.read_bytes())
    prev = gd.plan()
    ds.check(
        p["parent"] == gd.PROTOCOL
        and p["assets"] == prev["assets"]
        and p["training"] == prev["train"] + prev["validation"]
        and p["development"] == prev["blind"]
        and min(p["holdout"]) > max(p["development"]),
        "invalid period",
    )
    return p


def fetch():
    p = plan()
    folder = ROOT / "public"
    ds.check(not folder.is_symlink() and folder.resolve().parent == ROOT.resolve(), "archive path")
    folder.mkdir(exist_ok=True)
    entries = []
    for m in p["holdout"]:
        for sym in p["assets"]:
            url = archive.archive_url(sym, m)
            name = url.split("/")[-1]
            file = folder / name
            seal = folder / (name + ".CHECKSUM")
            ds.check(not file.is_symlink() and not seal.is_symlink(), "archive link")
            raw = seal.read_bytes() if seal.is_file() else archive.public(url + ".CHECKSUM", 512)
            digest = archive.checksum(raw, name)
            content = file.read_bytes() if file.is_file() else archive.public(url, 8_000_000)
            ds.check(hashlib.sha256(content).hexdigest() == digest, "price digest")
            archive.retain(file, content)
            archive.retain(seal, raw)
            entries.append(dict(url=url, sha256=digest, bytes=len(content)))
            print(name, len(content), digest[:12], flush=True)
    ds.check(hashlib.sha256(ds.encode(entries)).hexdigest() == TEST, "different archive version")
    archive.retain(ROOT / "archives.json", ds.encode(entries))
    print(ds.digest(ROOT / "archives.json"), flush=True)


def prices(month, p):
    if month in p["training"] + p["development"]:
        return gd.prices(month, gd.plan())
    ds.check(month in p["holdout"], "unregistered price month")
    manifest = ROOT / "archives.json"
    ds.check(ds.digest(manifest) == TEST, "different reserve")
    records = {row["url"]: row for row in json.loads(manifest.read_bytes())}
    columns = []
    for asset in p["assets"]:
        url = archive.archive_url(asset, month)
        columns.append(archive.series(ROOT / "public" / url.split("/")[-1], records[url], month))
    return np.stack(columns, axis=1)


def panel(values, assets, train):
    ds.check(
        values.ndim == 2
        and values.shape[1] == len(assets)
        and len(values) >= 1201
        and (values > 0).all()
        and np.isfinite(values).all(),
        "invalid horizon inputs",
    )
    t = np.arange(915, len(values) - 241, 5) if train else np.arange(959, len(values) - 241, 240)
    width = len(assets)
    x = np.empty((len(t), width, 64), dtype=np.float32)
    scale = np.empty((len(t), width))
    for offset in np.unique(t % 15):
        mask = t % 15 == offset
        sampled = values[offset::15]
        # Only feature columns of this scale transformation are kept. Rebuild all outcomes below.
        prepared = gd.panel(sampled, assets, step=1)
        pos = (t[mask] - offset) // 15 - 61
        ds.check((pos >= 0).all() and (pos < len(prepared["minute"]) // width).all(), "unaligned horizon")
        x[mask] = prepared["x"].reshape(-1, width, 64)[pos]
        changes = np.diff(np.log(sampled), axis=0) * 1e4
        cum = np.vstack([np.zeros(width), np.cumsum(changes**2, axis=0)])
        rms = np.maximum(0, (cum[pos + 61] - cum[pos + 1]) / 60)
        scale[mask] = np.sqrt(25 + 16 * rms).clip(5, 600)
    entry = values[t + 1]
    terminal = values[t + 241]
    path = np.lib.stride_tricks.sliding_window_view(values, 240, axis=0)
    adverse = np.concatenate([path[c + 2].min(axis=-1) for c in np.array_split(t, max(1, len(t) // 512))])
    target = (terminal / entry - 1) * 10000
    return dict(
        x=x.reshape(-1, 64),
        scale=scale.ravel(),
        target=target.ravel(),
        drop=(adverse <= entry * 0.995).ravel(),
        minute=np.repeat(t, width),
    )


def prepare():
    p = plan()
    folder = ROOT / "inputs"
    folder.mkdir(exist_ok=False)
    manifest = {}
    for m in p["training"]:
        r = panel(prices(m, p), p["assets"], True)
        matrix = np.column_stack([r["x"], r["scale"], r["target"], r["drop"]]).astype(np.float32)
        dest = folder / (m + ".npy")
        ds.check(matrix.shape[1] == 67 and np.isfinite(matrix).all(), "invalid training matrix")
        with dest.open("xb") as f:
            np.save(f, matrix, allow_pickle=False)
        manifest[m] = dict(n=len(matrix), sha256=ds.digest(dest))
        print(m, len(matrix), flush=True)
    ds.save(folder / "receipt.json", dict(protocol=LOCK, builder=ds.digest(__file__), months=manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "prepare"])
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        prepare()
