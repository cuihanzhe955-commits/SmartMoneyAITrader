"""Archive intake for the sealed, offline calibration holdout."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_inputs as cfg
from scripts import spot_edge_data as market
from scripts import spot_flow_archives as fa
from scripts import spot_flow_data as flow
from scripts import spot_model_store as store
from scripts import spot_netprofit_data as ds
from scripts import spot_regime_data as rd

CONTEXT = Path("artifacts/dec14-shadow-tcn-v1")
FUNDING_HEADER = b"calc_time,funding_interval_hours,last_funding_rate"
check = store.require


def sources(p):
    """Return the exact remote and local cohorts in manifest order."""
    remote = [ds.archive.archive_url(s, m) for m in p["holdout"] for s in p["targets"]]
    remote += [fa.funding(s, m) for m in p["holdout"] for s in fa.RATES]
    local = [ds.archive.archive_url(s, m) for m in p["context_warmup"] + p["holdout"] for s in fa.RATES]
    check(len(remote) == 24 and len(local) == 8 and len(set(remote + local)) == 32, "wrong coverage")
    return remote, local


def _path(url, remote):
    name = url.rsplit("/", 1)[1]
    if remote:
        folder = cfg.ROOT / "public"
    elif name.endswith("-2025-09.zip"):
        folder = CONTEXT / "tail/timing/public"
    else:
        folder = CONTEXT / "gpu2/public"
    return store.safe_path(folder / name)


def _model_digest():
    seal = store.safe_path(cfg.ROOT / "sealed.json")
    check(seal.is_file(), "model must be sealed before holdout access")
    receipt = fa.read(seal)
    check(receipt.get("protocol") == cfg.LOCK, "seal protocol mismatch")
    model = store.safe_path(cfg.ROOT / "models/model.json")
    check(model.is_file(), "sealed model manifest missing")
    digest = store.digest(model)
    check(receipt.get("model") == digest, "seal model mismatch")
    return digest


def _sidecar(path):
    return store.safe_path(path.with_suffix(".zip.CHECKSUM"))


def _size_limit(url):
    return 65_536 if "/fundingRate/" in url else 8_000_000


def _verify(path, row, url):
    check(row["url"] == url and type(row["bytes"]) is int, "archive entry mismatch")
    check(0 < row["bytes"] <= _size_limit(url), "archive size outside bound")
    sidecar = _sidecar(path)
    check(path.is_file() and sidecar.is_file() and 0 < sidecar.stat().st_size <= 512, "invalid archive pair")
    fa.verify(path, row)


def _entry(path, url, api=None):
    sidecar = _sidecar(path)
    has_sidecar = sidecar.exists()
    if has_sidecar:
        check(sidecar.is_file() and 0 < sidecar.stat().st_size <= 512, "invalid checksum sidecar")
        raw = sidecar.read_bytes()
    else:
        check(api is not None, "local context checksum missing")
        raw = api.read(url + ".CHECKSUM", 512)
    sha = ds.archive.checksum(raw, path.name)
    if path.exists():
        check(path.is_file() and 0 < path.stat().st_size <= _size_limit(url), "invalid retained archive")
        check(store.digest(path) == sha, "retained archive differs from checksum")
    else:
        check(api is not None, "local context archive missing")
        store.publish_file(path, data=api.read(url, _size_limit(url)), expected=sha)
    if not has_sidecar:
        store.publish_file(sidecar, data=raw)
    row = {"url": url, "bytes": path.stat().st_size, "sha256": sha}
    _verify(path, row, url)
    return row


def _inventory(receipt, model, remote, local):
    rows = receipt["files"]
    check(
        receipt["protocol"] == cfg.LOCK
        and receipt["model"] == model
        and [row["url"] for row in rows] == remote + local,
        "unexpected archive inventory",
    )
    return {row["url"]: row for row in rows}


def verified():
    model = _model_digest()
    remote, local = sources(cfg.plan())
    receipt = fa.read(store.safe_path(cfg.ROOT / "archives.json"))
    inventory = _inventory(receipt, model, remote, local)
    for url, row in inventory.items():
        _verify(_path(url, url in remote), row, url)
    return inventory


def fetch():
    model = _model_digest()
    remote, local = sources(cfg.plan())
    receipt_path = store.safe_path(cfg.ROOT / "archives.json")
    if receipt_path.exists():
        return verified()

    # Verify both context anchors before opening the public client.
    context_rows = [_entry(_path(url, False), url) for url in local]
    api = ds.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = set(remote) | {url + ".CHECKSUM" for url in remote}
    rows = []
    try:
        for url in remote:
            ds.yield_for_desk()
            path = _path(url, True)
            rows.append(_entry(path, url, api))
            print("verified", len(rows), path.name, rows[-1]["bytes"], flush=True)
    finally:
        api.close()
    check(_model_digest() == model, "model seal changed during intake")
    receipt = {"protocol": cfg.LOCK, "model": model, "files": rows + context_rows}
    store.publish_file(receipt_path, data=store.encode(receipt))
    return verified()


def _timestamp(field, width):
    # Check the text before converting to floats, which can round a fractional microsecond away.
    check(len(field) == width and field.isdigit(), "invalid archive timestamp")
    return int(field)


def _load(path, rate):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        check(
            len(members) == 1
            and members[0].filename == path.stem + ".csv"
            and 0 < members[0].file_size <= 18_000_000,
            "unexpected archive member",
        )
        with archive.open(members[0]) as csv:
            if rate:
                check(csv.readline().strip() == FUNDING_HEADER, "unexpected funding header")
                converters = {0: lambda field: _timestamp(field, 13)}
            else:
                converters = {col: lambda field: _timestamp(field, 16) for col in (0, 6)}
            return np.loadtxt(csv, delimiter=",", comments=None, ndmin=2, converters=converters)


def _spot(rows, month):
    n = flow.size(month)
    check(rows.ndim == 2 and rows.shape[1] == 12 and 0 < len(rows) <= n, "invalid spot rows")
    check(np.isfinite(rows).all(), "nonfinite spot value")
    origin = rd.start(month) * 1_000
    minute = 60_000_000
    opening = rows[:, 0]
    check(
        opening[0] >= origin
        and opening[-1] < origin + n * minute
        and (np.diff(opening) > 0).all()
        and ((opening - origin) % minute == 0).all()
        and (rows[:, 6] == opening + minute - 1).all(),
        "invalid spot microsecond chronology",
    )
    check((rows[:, 9] <= rows[:, 5]).all(), "bad taker base volume")
    millis = rows.copy()
    millis[:, [0, 6]] = rows[:, [0, 6]] // 1_000
    return market.candle(millis, month)


def _funding(rows, month):
    check(rows.ndim == 2 and rows.shape[1] == 3 and len(rows) > 0, "invalid funding rows")
    start = rd.start(month)
    times = rows[:, 0]
    check(
        np.isfinite(rows).all()
        and (times % 1 == 0).all()
        and (times >= start).all()
        and (times < start + flow.size(month) * rd.MINUTE).all(),
        "invalid funding millisecond timestamps",
    )
    return market.funding(rows, month)


def read(p, s, m, inventory, *, rate=False):
    remote, local = sources(p)
    url = fa.funding(s, m) if rate else ds.archive.archive_url(s, m)
    check((url in remote or url in local) and url in inventory, "undeclared holdout input")
    path = _path(url, url in remote)
    _verify(path, inventory[url], url)
    rows = _load(path, rate)
    return _funding(rows, m) if rate else _spot(rows, m)


if __name__ == "__main__":
    fetch()
