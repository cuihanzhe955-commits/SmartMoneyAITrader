"""Closed one-minute Binance spot candles for the amplitude observer."""

import http.client
import json
import math
import ssl
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import BoundedSemaphore, Lock
from time import monotonic
from urllib.parse import urlencode

import numpy as np

ASSETS = (
    "ADAUSDT",
    "AVAXUSDT",
    "BTCUSDT",
    "DOGEUSDT",
    "ETHUSDT",
    "LINKUSDT",
    "SOLUSDT",
    "XRPUSDT",
)
MINUTE_MS = 60_000
_HOST = "data-api.binance.vision"
_TIMEOUT = 4.0
_MAX_BODY = 1_048_576
_REFUSALS = {
    403: "public data access forbidden",
    418: "public data IP ban",
    429: "public data rate limit",
    451: "public data unavailable for legal reasons",
}
_request_slots = BoundedSemaphore(2)
_refusal_lock = Lock()
_refusal_status = None


class PublicRefused(RuntimeError):
    """The public endpoint refused access with a specific HTTP status."""

    def __init__(self, status):
        self.status = status
        super().__init__(f"HTTP {status}: {_REFUSALS[status]}")


def _remaining(deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("public candle request timed out")
    return remaining


def _get_klines(symbol, end_ms, count):
    global _refusal_status
    path = "/api/v3/klines?" + urlencode(
        {"symbol": symbol, "interval": "1m", "limit": count, "endTime": end_ms - 1}
    )
    with _request_slots:
        with _refusal_lock:
            if _refusal_status is not None:
                raise PublicRefused(_refusal_status)

        deadline = monotonic() + _TIMEOUT
        try:
            # Direct HTTPSConnection has no proxy, credential, or redirect handling.
            with closing(http.client.HTTPSConnection(_HOST, timeout=_TIMEOUT)) as connection:
                connection.connect()
                socket = connection.sock
                socket.settimeout(_remaining(deadline))
                connection.request("GET", path)
                socket.settimeout(_remaining(deadline))
                with connection.getresponse() as response:
                    if response.status in _REFUSALS:
                        with _refusal_lock:
                            if _refusal_status is None:
                                _refusal_status = response.status
                        raise PublicRefused(response.status)
                    if response.status != 200:
                        raise RuntimeError(f"public candle endpoint returned HTTP {response.status}")

                    body = bytearray()
                    while not response.isclosed():
                        socket.settimeout(_remaining(deadline))
                        chunk = response.read1(min(65_536, _MAX_BODY + 1 - len(body)))
                        if not chunk:
                            break
                        body.extend(chunk)
                        if len(body) > _MAX_BODY:
                            raise RuntimeError("public candle response exceeded the byte cap")
                    if response.length not in (None, 0):
                        raise RuntimeError("public candle response ended early")
                    _remaining(deadline)
        except TimeoutError:
            raise RuntimeError("public candle request timed out") from None
        except ssl.SSLCertVerificationError:
            raise ValueError("public candle certificate rejected") from None
        except (OSError, http.client.HTTPException):
            raise RuntimeError("public candle request failed") from None

    try:
        return json.loads(body, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ValueError("public candle response was not valid JSON") from None


def _reject_constant(_value):
    raise ValueError("non-finite JSON constant")


def _price(value):
    if type(value) not in (str, int, float):
        raise ValueError("invalid candle price")
    try:
        price = float(value)
    except (ValueError, OverflowError):
        raise ValueError("invalid candle price") from None
    if not math.isfinite(price) or price <= 0:
        raise ValueError("invalid candle price")
    return price


def _closes(rows, start_ms, count):
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("unexpected number of public candles")

    closes = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 12:
            raise ValueError("malformed public candle")
        open_ms = start_ms + index * MINUTE_MS
        if (
            type(row[0]) is not int
            or type(row[6]) is not int
            or row[0] != open_ms
            or row[6] != open_ms + MINUTE_MS - 1
        ):
            raise ValueError("public candles do not cover the exact closed minute grid")
        open_price, high, low, close_price = map(_price, row[1:5])
        if not (low <= min(open_price, close_price) <= max(open_price, close_price) <= high):
            raise ValueError("inconsistent public candle OHLC")
        closes.append(close_price)
    return closes


def read_panel(assets, end_ms, count, *, now_ms, fetch=_get_klines):
    """Read contiguous float64 closes over [end_ms - count * 1m, end_ms).

    The supplied now_ms is exchange time. An injected fetch accepts a symbol,
    exclusive end_ms, and count, and returns decoded Binance kline rows.
    """
    if tuple(assets) != ASSETS:
        raise ValueError("unexpected public spot assets or asset order")
    if type(count) is not int or not 1 <= count <= 1000:
        raise ValueError("public candle count must be an integer from 1 to 1000")
    if (
        type(end_ms) is not int
        or type(now_ms) is not int
        or end_ms % MINUTE_MS
        or end_ms > now_ms
        or end_ms < count * MINUTE_MS
    ):
        raise ValueError("public candle end must be a closed minute on the exchange clock")

    panel = np.empty((count, len(ASSETS)), dtype=np.float64)
    start_ms = end_ms - count * MINUTE_MS
    pending = iter(enumerate(ASSETS))
    lock = Lock()
    stopped = False

    def pull_columns():
        nonlocal stopped
        while True:
            with lock:
                task = None if stopped else next(pending, None)
            if task is None:
                return
            index, symbol = task
            try:
                panel[:, index] = _closes(fetch(symbol, end_ms, count), start_ms, count)
            except Exception:
                with lock:
                    stopped = True
                raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        workers = [executor.submit(pull_columns) for _ in range(2)]
    errors = [worker.exception() for worker in workers]
    refusal = next((error for error in errors if isinstance(error, PublicRefused)), None)
    if refusal is not None:
        raise refusal
    for error in errors:
        if error is not None:
            raise error
    return panel
