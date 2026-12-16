from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from scripts import spot_anchor_archives as archives

ASSETS = [
    "BATUSDT",
    "DASHUSDT",
    "BTCUSDT",
    "NEOUSDT",
    "ETHUSDT",
    "QTUMUSDT",
    "ZILUSDT",
    "ZRXUSDT",
]
PLAN = {
    "assets": ASSETS,
    "targets": ["BATUSDT", "DASHUSDT", "NEOUSDT", "QTUMUSDT", "ZILUSDT", "ZRXUSDT"],
    "months": ["2025-10", "2025-11", "2025-12"]
    + [f"2026-{month:02d}" for month in range(1, 12)],
}
UNIT = "2025-10"
STEP = 60_000_000


def url(symbol, month):
    return (
        "https://data.binance.vision/data/spot/monthly/klines/"
        f"{symbol}/1m/{symbol}-1m-{month}.zip"
    )


@pytest.fixture(autouse=True)
def no_live_transport(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("synthetic archive tests must not open the public client")

    monkeypatch.setattr(archives.arch.ds, "Public", forbidden)


def test_fixed_sources():
    files = archives.sources(PLAN)
    assert list(files) == [
        url(symbol, month) for month in PLAN["months"] for symbol in ASSETS
    ]
    assert sum(path.parent == archives.ROOT / "public" for path in files.values()) == 84
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for month in PLAN["months"]:
            if month < "2026-01":
                folder = Path("artifacts/dec14-shadow-tcn-v1/gpu2/public")
            elif month <= "2026-03":
                folder = Path("artifacts/dec14-shadow-tcn-v1/gpu2/four_hour/public")
            else:
                folder = Path("artifacts/dec14-amplitude-v2/public")
            assert files[url(symbol, month)] == folder / f"{symbol}-1m-{month}.zip"


@pytest.mark.parametrize("field", ["assets", "targets", "months"])
def test_archive_cohort_order_is_frozen(field):
    with pytest.raises(ValueError, match="archive cohort"):
        archives.sources({**PLAN, field: PLAN[field][::-1]})


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    root = tmp_path / "anchor"
    monkeypatch.setattr(archives, "ROOT", root)
    model = root / "models/model.json"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"{}")
    protocol = root / "protocol.json"
    protocol.write_bytes(archives.store.encode(PLAN))
    (root / "sealed.json").write_bytes(
        archives.store.encode(
            {
                "protocol": archives.store.digest(protocol),
                "model": archives.store.digest(model),
            }
        )
    )
    return root


@pytest.mark.parametrize("path", ["protocol.json", "models/model.json"])
def test_binding_hashes_exact_bytes_before_opening_transport(frozen, path):
    with pytest.raises(ValueError, match="differs from the frozen protocol"):
        archives.fetch({**PLAN, "extra": True})
    changed = frozen / path
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        archives.fetch(PLAN)


def _write_pair(path, source, payload):
    checksum = path.with_suffix(".zip.CHECKSUM")
    digest = archives.store.sha(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    checksum.write_text(f"{digest} {path.name}\n", encoding="ascii")
    return path, {"url": source, "bytes": len(payload), "sha256": digest}


@pytest.mark.parametrize("status", [200, 404])
def test_fetch_fixed_allowlist_and_write_once_receipt(monkeypatch, frozen, status):
    local_url = url("BTCUSDT", UNIT)
    remote_url = url("BATUSDT", UNIT)
    local_path = frozen.parent / "context" / local_url.rsplit("/", 1)[-1]
    remote_path = frozen / "public" / remote_url.rsplit("/", 1)[-1]
    local = _write_pair(local_path, local_url, b"context")
    payload = b"synthetic transport, parser covered separately"
    calls = []
    monkeypatch.setattr(
        archives, "sources", lambda _p: {remote_url: remote_path, local_url: local_path}
    )
    monkeypatch.setattr(archives.swing, "_spot", lambda *_args: None)

    class PublicFixture:
        def __init__(self, _p):
            self.allow = set()

        def read(self, source, limit):
            assert self.allow == {remote_url, remote_url + ".CHECKSUM"}
            assert source in self.allow and limit > 0
            calls.append(source)
            if status == 404:
                raise archives.arch.ds.Refusal("public archive HTTP 404")
            if source.endswith(".CHECKSUM"):
                sha = archives.store.sha(payload)
                return f"{sha} {remote_path.name}\n".encode("ascii")
            return payload

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(archives.arch.ds, "Public", PublicFixture)
    receipt = frozen / "archives.json"
    if status == 404:
        with pytest.raises(ValueError, match="anchor archive unavailable.*HTTP 404"):
            archives.fetch(PLAN)
        assert not receipt.exists()
        assert calls == [remote_url + ".CHECKSUM", "closed"]
        return

    files = archives.fetch(PLAN)
    assert list(files) == [remote_url, local_url]
    assert files[local_url] == local
    assert all(path.is_absolute() for path, _row in files.values())
    before = receipt.read_bytes()
    assert archives.fetch(PLAN) == archives.inventory(PLAN) == files
    assert calls == [remote_url + ".CHECKSUM", remote_url, "closed"]
    remote_path.write_bytes(b"tampered payload")
    with pytest.raises(ValueError, match="archive changed"):
        archives.fetch(PLAN)
    assert receipt.read_bytes() == before


def _monthly_pair(path, source, price, *, shift_last=False):
    count = archives.arch.flow.size(UNIT)
    start = archives.ledger._start(UNIT) * 1_000_000
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zipped:
        rows = []
        for index in range(count):
            opened = start + index * STEP
            closed = opened + STEP - 1 + int(shift_last and index == count - 1)
            close = price + index % 3
            rows.append(
                f"{opened},{price},{price + 2},{price - 1},{close},5,{closed},500,7,3,300,0\n"
            )
        zipped.writestr(path.stem + ".csv", "".join(rows))
    return _write_pair(path, source, path.read_bytes())


@pytest.fixture(scope="module")
def month_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("anchor-history")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(archives, "ROOT", root / "anchor")
        patch.setattr(archives.arch, "CONTEXT", root / "context")
        expected = archives.sources(PLAN)
    files = {}
    for index, symbol in reversed(list(enumerate(ASSETS))):
        source = url(symbol, UNIT)
        path = expected[source]
        path.parent.mkdir(parents=True, exist_ok=True)
        files[source] = _monthly_pair(path, source, 100 + index)
    return root, files


@pytest.fixture
def month(monkeypatch, month_files):
    root, files = month_files
    monkeypatch.setattr(archives, "ROOT", root / "anchor")
    monkeypatch.setattr(archives.arch, "CONTEXT", root / "context")
    return files.copy()


def test_monthly_alignment_and_independent_parser(monkeypatch, month):
    bars, tape = archives.read(PLAN, month, UNIT)
    count = 31 * 1440
    assert bars.shape == (count, 8)
    assert tape.shape == (count, 8, 3)
    np.testing.assert_array_equal(bars[:3], np.arange(100, 108) + np.arange(3)[:, None])
    np.testing.assert_array_equal(tape[-1, 6], [500, 300, 7])

    def forbidden(*_args):
        pytest.fail("independent closes used the primary parser")

    monkeypatch.setattr(archives.swing, "_spot", forbidden)
    np.testing.assert_array_equal(archives.independent_closes(PLAN, month, UNIT), bars)


def test_unknown_month_missing_archive_or_unexpected_path_fails(month):
    with pytest.raises(ValueError, match="undeclared anchor month"):
        archives.read(PLAN, month, "2026-12")
    source = url(ASSETS[0], UNIT)
    actual, row = month[source]
    month[source] = (actual.with_name("foreign.zip"), row)
    with pytest.raises(ValueError, match="unexpected path"):
        archives.independent_closes(PLAN, month, UNIT)
    del month[source]
    with pytest.raises(ValueError, match="missing declared archive"):
        archives.read(PLAN, month, UNIT)


def test_both_parsers_reject_shifted_last_bar(monkeypatch, tmp_path):
    monkeypatch.setattr(archives, "ROOT", tmp_path)
    source = url(ASSETS[0], UNIT)
    path = archives.sources(PLAN)[source]
    path.parent.mkdir(parents=True)
    files = {source: _monthly_pair(path, source, 100, shift_last=True)}
    with pytest.raises(ValueError, match="off-grid"):
        archives.read(PLAN, files, UNIT)
    with pytest.raises(ValueError, match="minute clock mismatch"):
        archives.independent_closes(PLAN, files, UNIT)
