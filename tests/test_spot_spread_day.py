"""Synthetic checks for the fixed historical UTC supplement."""

import json
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from scripts import spot_spread_day as day

PLAN = {
    "assets": list(day.ASSETS),
    "recent_start_ms": day.START,
    "recent_minutes": day.MINUTES,
    "permissions": {"demo": False, "live": False, "promotion": False, "trade": False},
}


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(day.time, "time_ns", lambda: day.END * 1_000_000)

    def forbidden(*args, **kwargs):
        pytest.fail("network attempted")

    monkeypatch.setattr(day.tide.client, "HTTPSConnection", forbidden)
    protocol = day.ROOT / "protocol.json"
    model = day.ROOT / "models/model.json"
    model.parent.mkdir(parents=True)
    protocol.write_bytes(day.store.encode(PLAN))
    model.write_bytes(b"{}")
    (day.ROOT / "sealed.json").write_bytes(
        day.store.encode(
            {"protocol": day.store.digest(protocol), "model": day.store.digest(model)}
        )
    )
    return model


def raw(chunk):
    symbol = day.ASSETS.index(chunk.symbol)
    rows = []
    for i in range(720):
        opened = chunk.start + i * 60000
        price = str(1000 * (symbol + 1) + (opened - day.START) // 60000)
        rows.append(
            [
                opened,
                price,
                price,
                price,
                price,
                "1",
                opened + 59999,
                "100",
                1,
                "0.5",
                "50",
                "0",
            ]
        )
    return json.dumps(rows).encode()


def test_exact_grid():
    assert day.START == 1796965200000
    assert day.END - day.START == 7200 * 60000
    assert len(day.CHUNKS) == len({c.stem for c in day.CHUNKS}) == 80
    for i, asset in enumerate(day.ASSETS):
        chunks = day.CHUNKS[10 * i : 10 * i + 10]
        for j, c in enumerate(chunks):
            start = day.START + j * 720 * 60000
            assert c.start == start and c.symbol == asset
            url = urlsplit(c.request)
            assert url.path == "/api/v3/klines"
            assert parse_qs(url.query) == {
                "symbol": [asset],
                "interval": ["1m"],
                "limit": ["720"],
                "timeZone": ["0"],
                "startTime": [str(start)],
                "endTime": [str(start + 720 * 60000 - 1)],
            }
    assert day.CHUNKS[-1].start + 720 * 60000 == day.END


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"recent_start_ms": day.START - 60_000}, "scope"),
        ({"recent_minutes": 7199}, "scope"),
        ({"assets": list(reversed(day.ASSETS))}, "scope"),
        ({"permissions": {"live": True}}, "offline"),
        ({"permissions": {}}, "offline"),
        ({"permissions": {"live": 0}}, "offline"),
        ({"unexpected": True}, "protocol"),
    ],
)
def test_plan_rejected_before_transport(sealed, change, error):
    with pytest.raises(ValueError, match=error):
        day.fetch({**PLAN, **change})


def test_unclosed_and_unsealed_rejected(sealed, monkeypatch):
    monkeypatch.setattr(day.time, "time_ns", lambda: day.END * 1_000_000 - 1_000_000)
    with pytest.raises(ValueError, match="has not closed"):
        day.fetch(PLAN)
    sealed.write_bytes(b'{"tampered": true}')
    with pytest.raises(ValueError, match="matching protocol and model seal"):
        day.fetch(PLAN)
    assert not (day.ROOT / day.MANIFEST).exists()


def test_partial_retry_receipt_hashes_and_full_shapes(sealed, monkeypatch):
    attempts = []

    def first_attempt(chunk):
        attempts.append(chunk)
        if chunk == day.CHUNKS[1]:
            raise TimeoutError("fixture")
        return raw(chunk)

    monkeypatch.setattr(day.tide, "_retrieve", first_attempt)
    with pytest.raises(TimeoutError, match="fixture"):
        day.fetch(PLAN)
    assert attempts == list(day.CHUNKS[:2])
    assert not (day.ROOT / day.MANIFEST).exists()

    def second_attempt(chunk):
        attempts.append(chunk)
        return raw(chunk)

    monkeypatch.setattr(day.tide, "_retrieve", second_attempt)
    receipt = day.fetch(PLAN)
    assert attempts[2:] == list(day.CHUNKS[1:])
    assert receipt["source"] == day.PROVENANCE
    assert receipt["source"]["official_archive_checksum"] is False
    assert day.fetch(PLAN) == receipt
    assert len(attempts) == 81

    paths = day.retained(PLAN)
    assert len(paths) == len(set(paths)) == 81
    assert all(not p.is_absolute() for p in paths)
    assert paths[0] == day.ROOT / day.MANIFEST
    bars, tape = day.read(PLAN)
    assert bars.shape == (7200, 8)
    assert tape.shape == (7200, 8, 3)
    expected = np.arange(7200)[:, None] + 1000 * np.arange(1, 9)[None, :]
    np.testing.assert_array_equal(bars, expected)
    np.testing.assert_array_equal(bars, day.independent_closes(PLAN))

    paths[1].write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        day.retained(PLAN)
    receipt["files"][1]["url"] = receipt["files"][0]["url"]
    paths[0].write_bytes(day.store.encode(receipt))
    with pytest.raises(ValueError, match="fixed request grid"):
        day.retained(PLAN)
