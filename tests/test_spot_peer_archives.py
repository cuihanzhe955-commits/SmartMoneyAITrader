from pathlib import Path
from threading import Barrier, Event, Lock

import numpy as np
import pytest

from scripts import spot_peer_archives as archives

ASSETS = [
    "ARBUSDT",
    "OPUSDT",
    "BTCUSDT",
    "STXUSDT",
    "ETHUSDT",
    "ARUSDT",
    "IMXUSDT",
    "ENSUSDT",
]
TARGETS = ["ARBUSDT", "OPUSDT", "STXUSDT", "ARUSDT", "IMXUSDT", "ENSUSDT"]
MONTHS = ["2025-10", "2025-11", "2025-12"] + [
    f"2026-{month:02d}" for month in range(1, 12)
]
PLAN = {"assets": ASSETS, "targets": TARGETS, "months": MONTHS}
UNIT = MONTHS[0]


def url(symbol, month=UNIT):
    return (
        "https://data.binance.vision/data/spot/monthly/klines/"
        f"{symbol}/1m/{symbol}-1m-{month}.zip"
    )


def _payload(source):
    return f"synthetic archive for {source}".encode("ascii")


def _sidecar(source):
    return (
        f"{archives.store.sha(_payload(source))} {source.rsplit('/', 1)[-1]}\n".encode(
            "ascii"
        )
    )


def _write_pair(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_payload(source))
    path.with_suffix(".zip.CHECKSUM").write_bytes(_sidecar(source))


@pytest.fixture(autouse=True)
def no_live_transport(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("synthetic archive tests must never open the public client")

    monkeypatch.setattr(archives.arch.ds, "Public", forbidden)


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    root = tmp_path / "peer"
    monkeypatch.setattr(archives, "ROOT", root)
    monkeypatch.setattr(archives.arch, "CONTEXT", tmp_path / "context")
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


@pytest.fixture
def one_month(monkeypatch, frozen):
    expected = {
        source: path
        for source, path in archives.sources(PLAN).items()
        if source.endswith(f"-{UNIT}.zip")
    }
    monkeypatch.setattr(archives, "sources", lambda _p: expected)
    monkeypatch.setattr(archives.swing, "_spot", lambda *_args: None)
    return expected


def test_frozen_cohort_and_source_order():
    assert archives.ROOT == Path("artifacts/dec15-peer-v1")
    assert archives.arch is archives.anchor.arch
    files = archives.sources(PLAN)
    assert list(files) == [url(symbol, month) for month in MONTHS for symbol in ASSETS]
    assert sum(path.parent == archives.ROOT / "public" for path in files.values()) == 84
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for month in MONTHS:
            if month < "2026-01":
                folder = Path("artifacts/dec14-shadow-tcn-v1/gpu2/public")
            elif month <= "2026-03":
                folder = Path("artifacts/dec14-shadow-tcn-v1/gpu2/four_hour/public")
            else:
                folder = Path("artifacts/dec14-amplitude-v2/public")
            assert files[url(symbol, month)] == folder / f"{symbol}-1m-{month}.zip"


@pytest.mark.parametrize("field", ["assets", "targets", "months"])
def test_rejects_changed_cohort(field):
    with pytest.raises(ValueError, match="archive cohort"):
        archives.sources({**PLAN, field: PLAN[field][::-1]})


@pytest.mark.parametrize("path", ["protocol.json", "models/model.json"])
def test_binding_hashes_exact_bytes_before_opening_transport(frozen, path):
    with pytest.raises(ValueError, match="differs from the frozen protocol"):
        archives.fetch({**PLAN, "extra": True})
    changed = frozen / path
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        archives.fetch(PLAN)


def test_validates_local_context_before_network(one_month):
    with pytest.raises(ValueError, match="local context checksum missing"):
        archives.fetch(PLAN)
    assert not (archives.ROOT / "archives.json").exists()


def test_two_concurrent_public_clients_and_ordered_manifest(monkeypatch, one_month):
    remote = {url(symbol) for symbol in TARGETS}
    allow = remote | {source + ".CHECKSUM" for source in remote}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        source = url(symbol)
        _write_pair(one_month[source], source)

    lock = Lock()
    initial_readers = Barrier(2, timeout=5)
    closed = []
    calls = []
    active = peak = 0

    class PublicFixture:
        def __init__(self, _p):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            self.urls = set()

        def read(self, source, limit):
            assert self.allow == allow
            assert source in allow and limit > 0
            base = source.removesuffix(".CHECKSUM")
            self.urls.add(base)
            with lock:
                calls.append(source)
                count = len(calls)
            if count <= 2:
                initial_readers.wait()
            return _sidecar(base) if source.endswith(".CHECKSUM") else _payload(base)

        def close(self):
            nonlocal active
            with lock:
                active -= 1
                closed.append(self.urls)

    monkeypatch.setattr(archives.arch.ds, "Public", PublicFixture)
    files = archives.fetch(PLAN)
    assert files == archives.inventory(PLAN) == archives.fetch(PLAN)
    assert list(files) == list(one_month)
    assert len(calls) == len(allow) and set(calls) == allow
    assert len(closed) == len(TARGETS)
    assert all(len(sources) == 1 for sources in closed)
    assert active == 0 and peak == 2

    seal = archives.ROOT / "sealed.json"
    seal.write_bytes(seal.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="receipt differs"):
        archives.inventory(PLAN)


def test_transfer_failure_keeps_completed_pair_for_retry(monkeypatch, one_month):
    first, second = map(url, TARGETS[:2])
    expected = {source: one_month[source] for source in (first, second)}
    monkeypatch.setattr(archives, "sources", lambda _p: expected)
    first_verified = Event()
    calls = []
    fail = True

    def spot(path, period):
        assert period == UNIT
        if path == expected[first]:
            assert path.with_suffix(".zip.CHECKSUM").is_file()
            first_verified.set()

    class PublicFixture:
        def __init__(self, _p):
            pass

        def read(self, source, _limit):
            calls.append(source)
            base = source.removesuffix(".CHECKSUM")
            if base == second and fail and source == second:
                assert first_verified.wait(timeout=5)
                raise OSError("public transfer retries exhausted")
            return _sidecar(base) if source.endswith(".CHECKSUM") else _payload(base)

        def close(self):
            pass

    monkeypatch.setattr(archives.arch.ds, "Public", PublicFixture)
    monkeypatch.setattr(archives.swing, "_spot", spot)
    with pytest.raises(ValueError, match="peer archive unavailable.*retries exhausted"):
        archives.fetch(PLAN)
    assert not (archives.ROOT / "archives.json").exists()
    assert expected[first].read_bytes() == _payload(first)
    assert not expected[second].exists()
    assert not expected[second].with_suffix(".zip.CHECKSUM").exists()

    fail = False
    calls.clear()
    assert list(archives.fetch(PLAN)) == list(expected)
    assert calls == [second + ".CHECKSUM", second]


def test_rejects_duplicate_destinations(monkeypatch, one_month):
    first, second = map(url, TARGETS[:2])
    monkeypatch.setattr(
        archives,
        "sources",
        lambda _p: {first: one_month[first], second: one_month[first]},
    )
    with pytest.raises(ValueError, match="duplicate archive destinations"):
        archives.fetch(PLAN)


def test_competing_fetch_cannot_start_a_second_writer(one_month):
    with (
        archives.store.exclusive(archives.ROOT / "archives.lock.txt"),
        pytest.raises(OSError),
    ):
        archives.fetch(PLAN)
    assert not (archives.ROOT / "archives.json").exists()


def test_scoring_reads_only_verified_receipt_rows(monkeypatch, one_month):
    for source, path in one_month.items():
        _write_pair(path, source)
    with pytest.raises(ValueError, match="required file missing: archives.json"):
        archives.read(PLAN, {}, UNIT)
    files = archives.fetch(PLAN)
    positions = {path: index for index, path in enumerate(one_month.values())}
    monkeypatch.setattr(
        archives.swing,
        "_spot",
        lambda path, _unit: (np.array([positions[path]]), np.zeros((1, 3))),
    )
    monkeypatch.setattr(
        archives.ledger,
        "_minute_closes",
        lambda path, _stem, _unit: np.array([positions[path]]),
    )
    closes, tape = archives.read(PLAN, files, UNIT)
    np.testing.assert_array_equal(closes, np.arange(8)[None, :])
    assert tape.shape == (1, 8, 3)
    np.testing.assert_array_equal(
        archives.independent_closes(PLAN, files, UNIT), closes
    )

    first = url(ASSETS[0])
    path, row = files[first]
    wrong = {**files, first: (path, {**row, "bytes": row["bytes"] + 1})}
    with pytest.raises(ValueError, match="entry differs from receipt"):
        archives.independent_closes(PLAN, wrong, UNIT)
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive changed"):
        archives.read(PLAN, files, UNIT)


def test_invalid_archive_never_publishes_receipt(monkeypatch, one_month):
    for source, path in one_month.items():
        _write_pair(path, source)

    def invalid(path, _unit):
        if path == one_month[url(TARGETS[0])]:
            raise ValueError("off-grid fixture")

    monkeypatch.setattr(archives.swing, "_spot", invalid)
    with pytest.raises(ValueError, match="peer archive unavailable.*off-grid fixture"):
        archives.fetch(PLAN)
    assert not (archives.ROOT / "archives.json").exists()
