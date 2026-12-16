"""Offline tests for Spot Demo's WebSocket and public REST backup coordination."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

import scripts.spot_demo_market as market

NOW_MS = 1_760_000_000_000


class Clock:
    def __init__(self):
        self.elapsed_ms = 0

    def monotonic(self):
        return self.elapsed_ms / 1000

    def millis(self):
        return NOW_MS + self.elapsed_ms


class Stop:
    def __init__(self):
        self.stopped = False
        self.waits = []

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def wait(self, timeout):
        self.waits.append(timeout)
        self.set()
        return True


class Future:
    def __init__(self, clock, ready_at, value):
        self.clock = clock
        self.ready_at = ready_at
        self.value = value
        self.result_at = []

    def done(self):
        return self.clock.elapsed_ms >= self.ready_at

    def result(self):
        self.result_at.append(self.clock.elapsed_ms)
        assert self.done(), "Coordinator synchronously waited for an unfinished backup"
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class Pool:
    def __init__(self, clock, future):
        self.clock = clock
        self.future = future
        self.submissions = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, action):
        self.submissions.append((self.clock.elapsed_ms, action))
        return self.future


class Socket:
    def __init__(self, clock, stop, events, end_at):
        self.clock = clock
        self.stop = stop
        self.events = iter(events)
        self.next_event = next(self.events, None)
        self.end_at = end_at
        self.received_at = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def recv(self, timeout):
        deadline = self.clock.elapsed_ms + round(1000 * timeout)
        if self.next_event is not None and self.next_event[0] <= min(deadline, self.end_at):
            ts, message = self.next_event
            self.next_event = next(self.events, None)
            self.clock.elapsed_ms = ts
            self.received_at.append(ts)
            return message
        self.clock.elapsed_ms = min(deadline, self.end_at)
        if self.clock.elapsed_ms == self.end_at:
            self.stop.set()
        raise TimeoutError


def stream_message(symbol, elapsed_ms):
    stamp = NOW_MS + elapsed_ms
    return json.dumps(
        {
            "stream": f"{symbol.lower()}@ticker",
            "data": {
                "e": "24hrTicker",
                "E": stamp,
                "s": symbol,
                "b": "100.0",
                "a": "100.5",
                "B": "2.0",
                "A": "3.0",
                "c": "100.2",
                "q": "50000.0",
                "C": stamp,
            },
        }
    )


def run_loop(monkeypatch, *, events=(), ready_at, result, end_at, stop_after_rest=False, status=None):
    clock = Clock()
    stop = Stop()
    future = Future(clock, ready_at, result)
    pool = Pool(clock, future)
    socket = Socket(clock, stop, events, end_at)
    connects, workers, direct_calls, ticks, notices = [], [], [], [], []

    def connect(url, **kwargs):
        connects.append(clock.elapsed_ms)
        if status is not None:
            exc = RuntimeError(f"HTTP {status}")
            exc.response = SimpleNamespace(status_code=status)
            raise exc
        return socket

    def fake_executor(*, max_workers, thread_name_prefix):
        workers.append(max_workers)
        return pool

    def unexpected_batch():
        direct_calls.append(clock.elapsed_ms)
        raise ValueError("Unexpected synchronous request")

    def on_tick(quote, source):
        ticks.append((clock.elapsed_ms, source, quote["symbol"], quote["ts"]))
        if stop_after_rest and source == "REST":
            stop.set()

    ws = ModuleType("websockets")
    sync = ModuleType("websockets.sync")
    client = ModuleType("websockets.sync.client")
    ws.__path__ = sync.__path__ = []
    ws.sync, sync.client, client.connect = sync, client, connect
    for name, module in (("websockets", ws), ("websockets.sync", sync), ("websockets.sync.client", client)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(market, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(market, "millis", clock.millis)
    monkeypatch.setattr(market, "ThreadPoolExecutor", fake_executor)
    monkeypatch.setattr(market, "ticker_batch", unexpected_batch)

    market.market_loop(stop, on_tick, notices.append)

    assert workers == [1]
    assert direct_calls == []
    assert all(action is unexpected_batch for _, action in pool.submissions)
    return SimpleNamespace(
        connects=connects,
        result_at=future.result_at,
        submissions=[at for at, _ in pool.submissions],
        received_at=socket.received_at,
        ticks=ticks,
        notices=notices,
        waits=stop.waits,
    )


def test_silence_starts_one_backup_and_socket_stays_responsive_while_pending(monkeypatch):
    incoming = (2900, 8100, 12900)
    rest_ts = NOW_MS + 16500
    run = run_loop(
        monkeypatch,
        events=[(at, stream_message("ETHUSDT", at)) for at in incoming],
        ready_at=16900,
        result={"BTCUSDT": {"symbol": "BTCUSDT", "ts": rest_ts}},
        end_at=18000,
        stop_after_rest=True,
    )

    # This future remains pending beyond the 12-second backup cooldown.
    assert run.connects == [0]
    assert run.submissions == [2000]
    assert run.received_at == list(incoming)
    assert len(run.result_at) == 1 and 16900 <= run.result_at[0] < 17300
    assert run.ticks == [
        *((at, "WebSocket", "ETHUSDT", NOW_MS + at) for at in incoming),
        (run.result_at[0], "REST", "BTCUSDT", rest_ts),
    ]
    assert run.notices == []
    assert run.waits == []


def test_old_and_future_socket_snapshots_are_not_eligible(monkeypatch):
    run = run_loop(
        monkeypatch,
        events=[
            (400, stream_message("ETHUSDT", -5700)),
            (800, stream_message("BTCUSDT", 1200)),
            (1200, stream_message("LTCUSDT", 1200)),
        ],
        ready_at=0,
        result={},
        end_at=1800,
    )
    assert run.ticks == [(1200, "WebSocket", "LTCUSDT", NOW_MS + 1200)]
    assert not run.submissions


def test_healthy_stream_does_not_request_backup(monkeypatch):
    incoming = range(500, 15000, 1000)
    run = run_loop(
        monkeypatch,
        events=[(at, stream_message("ETHUSDT", at)) for at in incoming],
        ready_at=0,
        result={},
        end_at=15000,
    )

    assert run.connects == [0]
    assert run.submissions == run.result_at == run.waits == run.notices == []
    assert run.ticks == [(at, "WebSocket", "ETHUSDT", NOW_MS + at) for at in incoming]


@pytest.mark.parametrize("status", [403, 418, 429, 451])
def test_blocked_socket_stops_without_reconnect_or_rest(monkeypatch, status):
    run = run_loop(monkeypatch, status=status, ready_at=0, result={}, end_at=20000)

    assert run.connects == [0]
    assert run.submissions == run.result_at == run.ticks == run.waits == []
    assert run.notices == ["交易所拒绝或限制行情订阅，请核实资格与频率"]


@pytest.mark.parametrize("message, wait", [("access denied", 86400), ("rate limited", 90)])
def test_denied_rest_stops_without_a_reconnect_or_second_request(monkeypatch, message, wait):
    run = run_loop(
        monkeypatch,
        ready_at=2800,
        result=market.FeedDenied(message, wait=wait),
        events=[(3200, stream_message("ETHUSDT", 3200))],
        end_at=20000,
    )

    assert run.connects == [0]
    assert run.submissions == [2000]
    assert run.result_at == [2800]
    assert run.received_at == run.ticks == run.waits == []
    assert run.notices == ["交易所拒绝或限制备用行情，已停止订阅"]


def test_quote_that_expires_while_queued_is_dropped_at_dispatch(monkeypatch):
    queued = {
        "BTCUSDT": {"symbol": "BTCUSDT", "ts": NOW_MS + 2000},
        "ETHUSDT": {"symbol": "ETHUSDT", "ts": NOW_MS + 8400},
        "LTCUSDT": {"symbol": "LTCUSDT", "ts": NOW_MS + 8401},
    }
    run = run_loop(monkeypatch, ready_at=8400, result=queued, end_at=8800)

    assert run.connects == [0]
    assert run.submissions == [2000]
    assert run.result_at == [8400]
    assert run.ticks == [(8400, "REST", "ETHUSDT", NOW_MS + 8400)]
    assert queued["BTCUSDT"]["ts"] == NOW_MS + 2000
    assert run.notices == run.waits == []


def rest_rows():
    return [
        {
            "symbol": symbol,
            "bidPrice": "100.0",
            "askPrice": "100.5",
            "bidQty": "2.0",
            "askQty": "3.0",
            "lastPrice": "100.2",
            "quoteVolume": "50000.0",
            "closeTime": NOW_MS - index * 100,
        }
        for index, symbol in enumerate(market.SYMBOLS)
    ]


def batch(rows):
    def fetch(endpoint, **params):
        assert endpoint == "ticker/24hr"
        assert json.loads(params["symbols"]) == list(market.SYMBOLS)
        return rows

    return market.ticker_batch(fetch=fetch, now=lambda: NOW_MS)


@pytest.mark.parametrize("problem", ["duplicate", "unknown", "missing_row", "missing_symbol"])
def test_rest_rejects_batch_with_invalid_symbol_identities(problem):
    rows = rest_rows()
    if problem == "duplicate":
        rows[-1]["symbol"] = rows[0]["symbol"]
    elif problem == "unknown":
        rows[-1]["symbol"] = "UNREQUESTEDUSDT"
    elif problem == "missing_row":
        rows.pop()
    else:
        del rows[-1]["symbol"]

    with pytest.raises(ValueError, match="批量行情标的"):
        batch(rows)


def test_rest_filters_stale_and_future_rows_without_discarding_fresh_pairs():
    rows = rest_rows()
    rows[0]["closeTime"] = NOW_MS - 6000
    rows[1]["closeTime"] = NOW_MS - 6001
    rows[2]["closeTime"] = NOW_MS + 1
    rows[3]["closeTime"] = NOW_MS + 2001

    quotes = batch(rows)

    assert quotes[rows[0]["symbol"]]["ts"] == NOW_MS - 6000
    assert set(quotes) == {rows[0]["symbol"], *(row["symbol"] for row in rows[4:])}


def test_rest_rejects_all_stale_batch():
    rows = rest_rows()
    for row in rows:
        row["closeTime"] = NOW_MS - 6001

    with pytest.raises(ValueError, match="没有新鲜的批量行情"):
        batch(rows)


def test_rest_mixed_batch_retains_13_fresh_original_timestamps():
    rows = rest_rows()
    for row in rows[-3:]:
        row["closeTime"] = NOW_MS - 6001
    close_times = [row["closeTime"] for row in rows]
    original_fresh = {row["symbol"]: row["closeTime"] for row in rows[:-3]}

    quotes = batch(rows)

    assert len(quotes) == 13
    assert {symbol: quote["ts"] for symbol, quote in quotes.items()} == original_fresh
    assert [row["closeTime"] for row in rows] == close_times
