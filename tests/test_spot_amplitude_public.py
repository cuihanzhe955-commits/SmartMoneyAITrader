"""Deterministic tests for public one-minute candle retrieval."""

import json
from threading import Barrier, Lock

import numpy as np
import pytest

from scripts import spot_amplitude_public as public

END_MS = 1_800_000_000_000
COUNT = 3


def _rows(symbol, end_ms, count):
    offset = public.ASSETS.index(symbol) * 10
    rows = []
    for index in range(count):
        start = end_ms - (count - index) * public.MINUTE_MS
        close = 100 + offset + index
        rows.append(
            [
                start,
                str(close),
                str(close + 1),
                str(close - 1),
                str(close),
                "1",
                start + public.MINUTE_MS - 1,
                "100",
                1,
                "1",
                "100",
                "0",
            ]
        )
    return rows


def test_panel_minute_and_asset_order_with_two_fetch_workers():
    barrier = Barrier(2, timeout=2.0)
    lock = Lock()
    calls = []

    def fetch(symbol, end_ms, count):
        assert (end_ms, count) == (END_MS, COUNT)
        with lock:
            calls.append(symbol)
            pair_waiting = len(calls) <= 2
        if pair_waiting:
            barrier.wait()
        return _rows(symbol, end_ms, count)

    panel = public.read_panel(public.ASSETS, END_MS, COUNT, now_ms=END_MS, fetch=fetch)
    assert panel.dtype == np.float64
    assert panel.flags.c_contiguous
    assert sorted(calls) == list(public.ASSETS)
    np.testing.assert_array_equal(panel, 100 + np.arange(COUNT)[:, None] + 10 * np.arange(len(public.ASSETS)))


@pytest.mark.parametrize(
    "assets,end_ms,count,now_ms",
    [
        (public.ASSETS[::-1], END_MS, COUNT, END_MS),
        (public.ASSETS, END_MS + 1, COUNT, END_MS + 1),
        (public.ASSETS, END_MS, COUNT, END_MS - 1),
        (public.ASSETS, END_MS, 0, END_MS),
        (public.ASSETS, END_MS, 1001, END_MS),
        (public.ASSETS, END_MS, True, END_MS),
        (public.ASSETS, END_MS, COUNT, float(END_MS)),
        (public.ASSETS, 0, COUNT, END_MS),
    ],
)
def test_request_validation_precedes_fetch(assets, end_ms, count, now_ms):
    def fetch(*_args):
        pytest.fail("invalid request reached fetch")

    with pytest.raises(ValueError):
        public.read_panel(assets, end_ms, count, now_ms=now_ms, fetch=fetch)


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: [],
        lambda rows: {"code": -1},
        lambda rows: rows[:-1],
        lambda rows: [*rows, rows[-1]],
        lambda rows: [rows[0], rows[0], rows[2]],
        lambda rows: list(reversed(rows)),
        lambda rows: [[*rows[0][:6], rows[0][6] - 1, *rows[0][7:]], *rows[1:]],
        lambda rows: [[str(rows[0][0]), *rows[0][1:]], *rows[1:]],
        lambda rows: [rows[0][:-1], *rows[1:]],
        lambda rows: [[rows[0][0], "nan", *rows[0][2:]], *rows[1:]],
        lambda rows: [[*rows[0][:4], "Infinity", *rows[0][5:]], *rows[1:]],
        lambda rows: [[*rows[0][:2], "0", *rows[0][3:]], *rows[1:]],
        lambda rows: [[*rows[0][:3], "999999", *rows[0][4:]], *rows[1:]],
    ],
)
def test_panel_rejects_malformed_minutes(change):
    def fetch(symbol, end_ms, count):
        rows = _rows(symbol, end_ms, count)
        return change(rows) if symbol == public.ASSETS[0] else rows

    with pytest.raises(ValueError):
        public.read_panel(public.ASSETS, END_MS, COUNT, now_ms=END_MS + 100, fetch=fetch)


@pytest.mark.parametrize("count", [1, 1000])
def test_inclusive_count_boundaries(count):
    result = public.read_panel(public.ASSETS, END_MS, count, now_ms=END_MS, fetch=_rows)
    assert result.shape == (count, len(public.ASSETS))


class _Socket:
    def settimeout(self, seconds):
        assert 0 < seconds <= 4.0


class _FakeHTTPS:
    def __init__(self, host, *, timeout, requests, status, payload):
        assert host == "data-api.binance.vision"
        assert timeout == 4.0
        self.sock = _Socket()
        self.requests = requests
        self.status = status
        self.payload = payload
        self.cursor = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def close(self):
        self.sock = None

    def connect(self):
        pass

    def request(self, method, path):
        self.requests.append((method, path))

    def getresponse(self):
        return self

    @property
    def length(self):
        return len(self.payload) - self.cursor

    def isclosed(self):
        return self.length == 0

    def read1(self, size):
        chunk = self.payload[self.cursor : self.cursor + size]
        self.cursor += len(chunk)
        return chunk


def _transport(monkeypatch, status, payload=b""):
    requests = []

    def connection(host, *, timeout):
        return _FakeHTTPS(host, timeout=timeout, requests=requests, status=status, payload=payload)

    monkeypatch.setattr(public, "_refusal_status", None)
    monkeypatch.setattr(public.http.client, "HTTPSConnection", connection)
    return requests


@pytest.mark.parametrize("status", [403, 418, 429, 451])
def test_public_refusal_stops_panel_and_latches_future_transport(monkeypatch, status):
    requests = _transport(monkeypatch, status)
    with pytest.raises(public.PublicRefused) as first:
        public.read_panel(public.ASSETS, END_MS, 1, now_ms=END_MS)
    assert first.value.status == status
    assert str(status) in str(first.value)
    assert 1 <= len(requests) <= 2
    allowed = {
        ("GET", f"/api/v3/klines?symbol={symbol}&interval=1m&limit=1&endTime={END_MS - 1}")
        for symbol in public.ASSETS[:2]
    }
    assert set(requests) <= allowed
    first_requests = requests.copy()
    with pytest.raises(public.PublicRefused) as later:
        public.read_panel(public.ASSETS, END_MS, 1, now_ms=END_MS)
    assert later.value.status == status
    assert requests == first_requests


def test_transport_decodes_kline_json(monkeypatch):
    rows = _rows("BTCUSDT", END_MS, 1)
    requests = _transport(monkeypatch, 200, json.dumps(rows).encode())
    assert public._get_klines("BTCUSDT", END_MS, 1) == rows
    assert len(requests) == 1


def test_redirect_is_terminal(monkeypatch):
    requests = _transport(monkeypatch, 301)
    with pytest.raises(RuntimeError, match="HTTP 301"):
        public._get_klines("BTCUSDT", END_MS, 1)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "payload,error,pattern",
    [
        (b"x" * (public._MAX_BODY + 1), RuntimeError, "byte cap"),
        (b"<html>private transport contents</html>", ValueError, "valid JSON"),
        (b"[NaN]", ValueError, "valid JSON"),
    ],
)
def test_bad_response_body(monkeypatch, payload, error, pattern):
    _transport(monkeypatch, 200, payload)
    with pytest.raises(error, match=pattern):
        public._get_klines("BTCUSDT", END_MS, 1)
