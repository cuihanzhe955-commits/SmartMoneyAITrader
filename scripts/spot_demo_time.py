"""Session-only UTC alignment from two public Binance clocks. Never sets the system clock."""

import http.client
import json
import ssl
import threading
import time
from contextlib import closing

HOSTS = ("data-api.binance.vision", "demo-api.binance.com")
TTL_SECONDS = 900


def _wall():
    return time.time_ns() // 1_000_000


def _sample(host, context):
    """A broken public time connection gets one fresh batch, never a partial quorum."""
    try:
        return _batch(host, context)
    except (TimeoutError, ConnectionError, http.client.IncompleteRead, ssl.SSLEOFError):
        return _batch(host, context)


def _batch(host, context):
    samples = []
    with closing(http.client.HTTPSConnection(host, 443, timeout=5, context=context)) as conn:
        # A cold TLS handshake can consume most of the first round trip.
        # Keep the original three probes. Only replace slow samples, never
        # sample around a disagreement, a bad payload or an HTTP rejection.
        for i in range(5):
            if i >= 3 and len(samples) >= 2:
                break
            start, mono = _wall(), time.monotonic()
            conn.request("GET", "/api/v3/time", headers={"Accept": "application/json"})
            reply = conn.getresponse()
            if reply.status != 200:
                raise ValueError("untrusted public clock")
            content = reply.read(1025)
            end, elapsed = _wall(), (time.monotonic() - mono) * 1000
            if len(content) > 1024:
                raise ValueError("untrusted public clock")
            stamp = json.loads(content).get("serverTime")
            if type(stamp) is not int or elapsed < 0 or abs(end - start - elapsed) > 100:
                raise ValueError("invalid public clock")
            if 0 <= elapsed <= 1200:
                samples.append((round(elapsed), stamp - (start + end) // 2))
    samples.sort()
    if len(samples) < 2 or abs(samples[0][1] - samples[1][1]) > 500:
        raise ValueError("public clock unstable")
    return samples[0]


class ExchangeTime:
    """Outside the interactive workspace the default remains the OS clock."""

    def __init__(self):
        self.lock = threading.RLock()
        self.active = False
        self.valid = False
        self.offset = 0
        self.measured = None
        self.max_rtt = None

    def now(self):
        with self.lock:
            return _wall() + self.offset

    def _healthy(self):
        if not self.active:
            return True
        if not self.valid or self.measured is None:
            return False
        start, mono = self.measured
        elapsed = time.monotonic() - mono
        return 0 <= elapsed <= TTL_SECONDS and abs(_wall() - start - elapsed * 1000) <= 500

    def ready(self):
        with self.lock:
            return self._healthy()

    def snapshot(self):
        with self.lock:
            return {
                "enabled": self.active,
                "verified": self.active and self._healthy(),
                "offset": self.offset if self.measured else None,
                "rtt": self.max_rtt,
                "at": self.measured[0] + self.offset if self.measured else None,
            }

    def refresh(self, probe=_sample):
        with self.lock:
            self.active = True
        try:
            ctx = ssl.create_default_context() if probe is _sample else None
            start, mono = _wall(), time.monotonic()
            results = [probe(host, ctx) for host in HOSTS]
            offsets = [value for _, value in results]
            if (
                any(type(v) is not int or abs(v) > 10_000 for v in offsets)
                or any(type(r) is not int or not 0 <= r <= 1200 for r, _ in results)
                or abs(offsets[0] - offsets[1]) > 500
                or abs((_wall() - start) - (time.monotonic() - mono) * 1000) > 200
            ):
                raise ValueError("clock disagreement")
            correction = round(sum(offsets) / 2)
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            TypeError,
            AttributeError,
            ArithmeticError,
        ):
            with self.lock:
                # Do not jump back to OS time and do not permit private calls.
                self.valid = False
            return False
        with self.lock:
            self.offset = correction
            self.measured = (_wall(), time.monotonic())
            self.max_rtt = max(r for r, _ in results)
            self.valid = True
        return True


EXCHANGE_TIME = ExchangeTime()
