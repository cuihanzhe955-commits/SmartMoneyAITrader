"""Synthetic contract tests for the sealed Tide public-history supplement."""

from http import client
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from scripts import spot_tide_day as day

PLAN = {"assets": list(day.ASSETS), "days": list(day.DAYS), "panel": "tide"}


@pytest.fixture(autouse=True)
def no_live_client(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("network attempted in a synthetic history test")

    monkeypatch.setattr(day.client, "HTTPSConnection", forbidden)


@pytest.fixture
def frozen(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(day.time, "time_ns", lambda: 1_797_379_200_000_000_000)
    monkeypatch.setattr(day.time, "sleep", lambda seconds: None)
    protocol = day.ROOT / "protocol.json"
    model = day.ROOT / "models/model.json"
    model.parent.mkdir(parents=True)
    protocol.write_bytes(day.store.encode(PLAN))
    model.write_bytes(b"{}")
    (day.ROOT / "sealed.json").write_bytes(
        day.store.encode(
            {
                "protocol": day.store.digest(protocol),
                "model": day.store.digest(model),
            }
        )
    )
    return model


def _rows(chunk):
    symbol = day.ASSETS.index(chunk.symbol)
    date = day.DAYS.index(chunk.day)
    base = ((symbol + 1) * 10_000) + (date * 1440) + (chunk.half * 720)
    return [
        [
            opened,
            str(price),
            str(price + 1),
            str(price - 1),
            str(price),
            "5.0",
            opened + 59_999,
            str(500 + index),
            7,
            "3.0",
            "300.1",
            "0",
        ]
        for index in range(720)
        for opened, price in [(chunk.start + index * 60_000, base + index)]
    ]


def test_fixed_historical_request_grid():
    assert day.ASSETS == (
        "AXSUSDT",
        "GALAUSDT",
        "BTCUSDT",
        "LPTUSDT",
        "ETHUSDT",
        "MASKUSDT",
        "ROSEUSDT",
        "SNXUSDT",
    )
    assert day.DAYS == (
        "2026-12-11",
        "2026-12-12",
        "2026-12-13",
        "2026-12-14",
        "2026-12-15",
    )
    assert len(day.CHUNKS) == 80
    assert day.CHUNKS[0].start == 1_796_947_200_000
    assert day.CHUNKS[-1].start + 720 * 60_000 == 1_797_379_200_000
    for index, chunk in enumerate(day.CHUNKS):
        assert chunk.symbol == day.ASSETS[index // 10]
        assert chunk.day == day.DAYS[index % 10 // 2]
        assert chunk.half == index % 2
        request = urlsplit(chunk.request)
        assert request.path == "/api/v3/klines" and not request.netloc
        assert parse_qs(request.query) == {
            "symbol": [chunk.symbol],
            "interval": ["1m"],
            "limit": ["720"],
            "timeZone": ["0"],
            "startTime": [str(chunk.start)],
            "endTime": [str(chunk.start + 43_199_999)],
        }


def test_scope_model_seal_and_unclosed_window_refuse_before_request(
    frozen, monkeypatch
):
    for altered in (
        {**PLAN, "assets": list(reversed(day.ASSETS))},
        {**PLAN, "days": [*day.DAYS[:-1], "2026-12-16"]},
    ):
        with pytest.raises(ValueError, match="scope"):
            day.fetch(altered)
    with pytest.raises(ValueError, match="frozen protocol"):
        day.fetch({**PLAN, "panel": "unbound"})
    monkeypatch.setattr(day.time, "time_ns", lambda: 1_797_379_199_999_999_999)
    with pytest.raises(ValueError, match="not fully closed"):
        day.fetch(PLAN)
    frozen.write_bytes(b'{"different":"model"}')
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        day.fetch(PLAN)
    assert not (day.ROOT / day.MANIFEST).exists()


def test_resume_verify_immutable_receipt_and_read_all_assets(frozen, monkeypatch):
    seen = []
    failed = day.CHUNKS[1]

    def synthetic(chunk):
        seen.append(chunk)
        if chunk == failed and seen.count(failed) == 1:
            raise ValueError("synthetic interrupted intake")
        return day.store.encode(_rows(chunk))

    monkeypatch.setattr(day, "_retrieve", synthetic)
    with pytest.raises(ValueError, match="synthetic interrupted"):
        day.fetch(PLAN)
    assert not (day.ROOT / day.MANIFEST).exists()
    (first_blob,) = (day.ROOT / "daily-klines").glob("*/*.json")
    first_mtime = first_blob.stat().st_mtime_ns

    receipt = day.fetch(PLAN)
    assert receipt["source"]["official_archive_checksum"] is False
    assert seen == [day.CHUNKS[0], failed, *day.CHUNKS[1:]]
    assert first_blob.stat().st_mtime_ns == first_mtime
    assert all(
        row["url"].startswith("https://data-api.binance.vision/api/v3/klines?")
        for row in receipt["files"]
    )
    assert day.fetch(PLAN) == receipt
    assert len(seen) == 81

    bars, tape = day.read(PLAN)
    assert bars.shape == (7200, 8)
    assert tape.shape == (7200, 8, 3)
    np.testing.assert_array_equal(
        bars, np.arange(7200)[:, None] + np.arange(1, 9) * 10_000
    )
    assert tape[0, 0].tolist() == [500.0, 300.1, 7.0]
    assert tape[719, -1].tolist() == [1219.0, 300.1, 7.0]
    assert tape[720, -1].tolist() == [500.0, 300.1, 7.0]

    def forbidden(*args):
        pytest.fail("independent close parser must not call primary")

    monkeypatch.setattr(day, "_primary", forbidden)
    np.testing.assert_array_equal(day.independent_closes(PLAN), bars)
    paths = day.paths(PLAN)
    assert paths[0] == Path("artifacts/dec16-tide-v1/daily-history.json")
    assert len(paths) == len(set(paths)) == 81
    assert first_blob in paths[1:]
    assert all(
        not path.is_absolute() and path.is_file() and "lock" not in path.name
        for path in paths
    )

    first_blob.write_bytes(first_blob.read_bytes().replace(b"300.1", b"300.2", 1))
    for reader in (day.read, day.independent_closes, day.paths, day.fetch):
        with pytest.raises(ValueError, match="hash mismatch"):
            reader(PLAN)


def test_corrupt_partial_is_not_refetched(frozen, monkeypatch):
    chunk = day.CHUNKS[0]
    raw = day.store.encode(_rows(chunk))
    path = day._chunk_path(chunk, day._binding(PLAN), day.store.sha(raw))
    day.store.publish_file(path, data=b"[]")
    with pytest.raises(ValueError, match="hash mismatch"):
        day.fetch(PLAN)
    assert not (day.ROOT / day.MANIFEST).exists()
    assert path.read_bytes() == b"[]"


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        (0, True, "exact UTC"),
        (0, 1_796_947_200_000.0, "exact UTC"),
        (6, 1_796_947_260_000, "exact UTC"),
        (2, "0.99", "inconsistent"),
        (4, "NaN", "invalid candle price"),
        (5, "-1", "volume"),
        (7, "1e1000", "volume"),
        (8, 7.5, "trade count"),
        (8, True, "trade count"),
        (9, "6.0", "taker"),
        (10, "500.00000000000001", "taker"),
    ],
)
def test_invalid_rows_fail_before_publishing(
    frozen, monkeypatch, field, replacement, message
):
    rows = _rows(day.CHUNKS[0])
    rows[0][field] = replacement
    requests = []

    def invalid(chunk):
        requests.append(chunk)
        return day.store.encode(rows)

    monkeypatch.setattr(day, "_retrieve", invalid)
    with pytest.raises(ValueError, match=message):
        day.fetch(PLAN)
    assert requests == [day.CHUNKS[0]]
    assert not (day.ROOT / day.MANIFEST).exists()
    assert not (day.ROOT / "daily-klines").exists()


@pytest.mark.parametrize("operation", ["skip", "duplicate", "reorder", "microseconds"])
def test_chronology_checks_for_both_parsers(operation):
    chunk = day.CHUNKS[0]
    rows = _rows(chunk)
    if operation == "skip":
        rows.pop()
    elif operation == "duplicate":
        rows[1] = rows[0]
    elif operation == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[0][0] *= 1000
    for parser in (day._primary, day._ledger_prices):
        with pytest.raises(ValueError, match="count|chunk|UTC|chronology"):
            parser(day.store.encode(rows), chunk.start)


@pytest.mark.parametrize(
    ("statuses", "message"),
    [
        ((client.IncompleteRead(b"partial", 42), 503, 200), None),
        ((503, 503, 503), "history unavailable"),
        ((200,), None),
        ((301,), "HTTP 301"),
        ((403,), "HTTP 403"),
        ((418,), "HTTP 418"),
        ((429,), "HTTP 429"),
        ((451,), "HTTP 451"),
    ],
)
def test_direct_host_only_and_bounded_retry(frozen, monkeypatch, statuses, message):
    sent, closed, delays = [], [], []
    responses = iter(statuses)

    class Response:
        length = 0

        def __init__(self, status):
            self.status = status if isinstance(status, int) else 200
            self.value = status

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def read(self, limit):
            assert limit == day.BODY_LIMIT + 1
            if isinstance(self.value, Exception):
                raise self.value
            return b"synthetic"

    class Connection:
        def __init__(self, host, *, timeout):
            assert host == "data-api.binance.vision" and timeout == 8

        def request(self, method, path):
            sent.append((method, path))

        def getresponse(self):
            return Response(next(responses))

        def close(self):
            closed.append(True)

    monkeypatch.setattr(day.client, "HTTPSConnection", Connection)
    monkeypatch.setattr(day.time, "sleep", delays.append)
    chunk = day.CHUNKS[-1]
    if message is None:
        assert day._retrieve(chunk) == b"synthetic"
    else:
        with pytest.raises(ValueError, match=message):
            day._retrieve(chunk)
    assert sent == [("GET", chunk.request)] * len(statuses)
    assert len(closed) == len(statuses)
    assert delays == [0.25 * ix for ix in range(1, len(statuses) + 1)]
