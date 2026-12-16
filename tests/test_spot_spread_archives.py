"""Verify sealed archive intake without a network connection."""

from pathlib import Path
from urllib.parse import urlsplit

import pytest

from scripts import spot_model_store as store
from scripts import spot_spread_archives as atlas
from scripts import spot_tide_archives as tide


def _plan():
    return {
        "months": list(atlas.MONTHS),
        "assets": list(atlas.ASSETS),
        "targets": list(atlas.TARGETS),
    }


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(store.encode(value))


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(atlas, "ROOT", tmp_path)
    plan = _plan()
    rows = {
        symbol: {atlas._url(symbol, unit): "a" * 64 for unit in atlas.MONTHS}
        for symbol in atlas.TARGETS
    }
    pins = tmp_path / "source-checksums.json"
    _write(pins, rows)
    plan["checksums"] = store.digest(pins)
    return plan, rows


def _seal(root, plan):
    protocol = root / "protocol.json"
    model = root / "models/model.json"
    _write(protocol, plan)
    _write(model, {"model": "fixture"})
    _write(
        root / "sealed.json",
        {"protocol": store.digest(protocol), "model": store.digest(model)},
    )


def test_cohort_is_frozen_and_market_context_reused(pinned):
    plan, _ = pinned
    out = atlas.sources(plan)
    previous = tide.sources(
        {"months": tide.MONTHS, "assets": tide.ASSETS, "targets": tide.TARGETS}
    )
    assert len(out) == len(set(out.values())) == 112
    assert {u for u, p in out.items() if p.parent == atlas.ROOT / "public"} == set(
        out
    ) - set(previous)
    assert len(set(out) & set(previous)) == 28
    for url in set(out) & set(previous):
        assert out[url] == previous[url]
    for field in ("months", "assets", "targets"):
        with pytest.raises(ValueError, match="cohort"):
            atlas.sources({**plan, field: plan[field][::-1]})


def test_source_pin_tampering_rejected(pinned):
    plan, rows = pinned
    assert len(atlas._frozen(plan)) == 84
    path = atlas.ROOT / "source-checksums.json"
    items = rows[atlas.TARGETS[0]]
    del items[next(iter(items))]
    _write(path, rows)
    with pytest.raises(ValueError, match="changed"):
        atlas._frozen(plan)
    with pytest.raises(ValueError, match="roster"):
        atlas._frozen({**plan, "checksums": store.digest(path)})


def test_fetch_rejects_missing_or_changed_seal_before_network(pinned, monkeypatch):
    plan, _ = pinned
    monkeypatch.setattr(
        atlas.arch.ds, "Public", lambda _: pytest.fail("unexpected transport")
    )
    with pytest.raises(ValueError, match="required file missing"):
        atlas.fetch(plan)
    _seal(atlas.ROOT, plan)
    _write(atlas.ROOT / "models/model.json", {"model": "altered"})
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        atlas.fetch(plan)


def test_inventory_rejects_receipt_pin_substitution(pinned, monkeypatch):
    plan, pins = pinned
    _seal(atlas.ROOT, plan)
    sources = atlas.sources(plan)
    flat = {url for rows in pins.values() for url in rows}
    records = [{"url": url, "sha256": "a" * 64, "bytes": 1} for url in sources]
    altered = next(row for row in records if row["url"] in flat)
    altered["sha256"] = "b" * 64
    _write(
        atlas.ROOT / "archives.json",
        {"binding": atlas._binding(plan), "files": records},
    )
    monkeypatch.setattr(
        atlas.arch, "_verify", lambda *args: pytest.fail("must reject receipt first")
    )
    with pytest.raises(ValueError, match="differs from source checksum"):
        atlas.inventory(plan)


def test_unknown_mapping_and_month_are_rejected(pinned):
    plan, _ = pinned
    files = {url: (path, {}) for url, path in atlas.sources(plan).items()}
    unit = atlas.MONTHS[0]
    with pytest.raises(ValueError, match="roster or month"):
        atlas.read(plan, files, "2020-01")
    with pytest.raises(ValueError, match="roster or month"):
        atlas.independent_closes(
            plan, {**files, "undeclared": (Path("elsewhere"), {})}, unit
        )


@pytest.mark.parametrize("bad_sidecar", [True, False])
def test_mismatch_never_publishes_bytes(tmp_path, monkeypatch, bad_sidecar):
    url = atlas._url(atlas.TARGETS[0], atlas.MONTHS[0])
    path = tmp_path / Path(urlsplit(url).path).name
    payload = b"expected bytes"
    bad_payload = b"altered bytes"
    pin = store.sha(payload)
    sidecar = (store.sha(bad_payload) if bad_sidecar else pin) + "  " + path.name + "\n"
    requests = []
    closed = []

    class FixtureTransport:
        def __init__(self, _):
            self.allow = set()

        def read(self, address, limit):
            assert address in self.allow
            requests.append(address)
            data = (
                sidecar.encode("ascii")
                if address.endswith(".CHECKSUM")
                else bad_payload
            )
            assert len(data) <= limit
            return data

        def close(self):
            closed.append(True)

    monkeypatch.setattr(atlas.arch.ds, "Public", FixtureTransport)
    with pytest.raises(
        ValueError,
        match="checksum changed" if bad_sidecar else "unexpected payload identity",
    ):
        atlas._target(url, path, {url, url + ".CHECKSUM"}, pin)
    assert requests == [url + ".CHECKSUM"] + ([] if bad_sidecar else [url])
    assert closed == [True]
    assert not path.exists()
    assert not atlas.arch._sidecar(path).exists()
