"""Public Binance Spot data only. No private transport, settings or account imports."""

import json
import math
import ssl
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from scripts.spot_demo_quotes import parse_stream, parse_tickers
from scripts.spot_demo_time import EXCHANGE_TIME
from scripts.weekly_learning_store import digest, encode, exclusive, publish

BASE = Path("artifacts/spot-demo-v1")
HISTORY = BASE / "public"
PUBLIC = "https://data-api.binance.vision/api/v3/"
WS = "wss://data-stream.binance.vision:443/stream?streams="
GROUPS = (
    ("NEAR", "UNI", "FIL", "AAVE"),
    ("TRX", "THETA", "ALGO", "VET"),
    ("BTC", "ETH", "LTC", "BCH"),
    ("XLM", "ETC", "DOT", "ATOM"),
)
SYMBOLS = tuple(x + "USDT" for group in GROUPS for x in group)
DAY = timedelta(days=1)
SPAN = 86400000
ANCHOR = date(2026, 10, 1)
EPOCH = date(1970, 1, 1)
MAX_BYTES = 2_500_000


def millis():
    return EXCHANGE_TIME.now()


def utc_day(ts):
    return EPOCH + timedelta(days=ts // SPAN)


def midnight(day):
    return (day - EPOCH).days * SPAN


class FeedError(ValueError):
    """A rate-limit or access refusal carries a mandatory backoff."""

    def __init__(self, message, wait=60):
        self.wait = wait
        super().__init__(message)


class FeedDenied(FeedError):
    """Access or rate refusal is terminal for this streaming session."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def public(endpoint, **params):
    if endpoint not in ("time", "klines", "ticker/24hr"):
        raise ValueError("只允许公开行情路径")
    target = PUBLIC + endpoint + ("?" + urlencode(params) if params else "")
    request = Request(target, headers={"Accept": "application/json", "User-Agent": "SMAT-Spot-Public/1"})
    try:
        opener = build_opener(NoRedirect(), HTTPSHandler(context=ssl.create_default_context()))
        with opener.open(request, timeout=15) as resp:
            if resp.status != 200 or resp.geturl() != target:
                raise FeedError("公开行情响应异常")
            data = resp.read(MAX_BYTES + 1)
        if not data or len(data) > MAX_BYTES:
            raise FeedError("公开行情长度异常")
        return json.loads(data)
    except HTTPError as exc:
        with exc:
            delay = str(exc.headers.get("Retry-After", ""))
            wait = int(delay) if delay.isdecimal() and len(delay) < 8 else 90
            if exc.code in (403, 451, 418):
                raise FeedDenied("公开行情拒绝访问，请核实平台使用资格", 86400) from None
            if exc.code == 429:
                raise FeedDenied("公开行情已限流，请核实请求频率", max(wait, 60)) from None
            raise FeedError(f"公开行情 HTTP {exc.code}，已暂停重试", max(wait, 60)) from None
    except (URLError, OSError, json.JSONDecodeError, UnicodeError):
        raise FeedError("公开行情暂时无法读取") from None


def clock(fetch=public, now=millis):
    start = now()
    value = fetch("time")
    end = now()
    stamp = value.get("serverTime") if isinstance(value, dict) else None
    if (
        type(stamp) is not int
        or not 0 <= end - start <= 18000
        or not start - 2000 <= stamp <= end + 2000
        or abs(end - stamp) > 18000
    ):
        raise FeedError("本地与币安时钟不一致，请先同步系统时间")
    return stamp


def ticker_batch(fetch=public, now=millis):
    rows = fetch("ticker/24hr", symbols=json.dumps(SYMBOLS, separators=(",", ":")))
    if not isinstance(rows, list) or len(rows) != len(SYMBOLS):
        raise ValueError("批量行情标的数量不符")
    stamp = now()
    quotes, seen = {}, set()
    for row in rows:
        sym = row.get("symbol") if isinstance(row, dict) else None
        if sym not in SYMBOLS or sym in seen:
            raise ValueError("批量行情标的缺失、重复或未请求")
        seen.add(sym)
        event = row.get("closeTime")
        if type(event) is not int or event < 0:
            raise ValueError("批量行情时间无效")
        # A thinly traded symbol may have an old rolling-window close. Never
        # restamp it, or let it invalidate a different symbol's fresh quote.
        if 0 <= stamp - event <= 6000:
            quotes.update(parse_tickers(row, [sym], stamp, max_age_ms=6000))
    if not quotes:
        raise ValueError("没有新鲜的批量行情")
    return quotes


def market_loop(stop, on_tick, notice):
    """Combined ticker stream, with public-only batch quotes during a reconnect."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="spot-public-backup") as pool:
        _stream_with_backup(stop, on_tick, notice, pool)


def _stream_with_backup(stop, on_tick, notice, pool):
    names = {s.lower() + "@ticker": s for s in SYMBOLS}
    delay = 2
    pending = None
    next_batch = 0.0
    while not stop.is_set():
        try:
            from websockets.sync.client import connect

            with connect(
                WS + "/".join(names),
                open_timeout=12,
                close_timeout=2,
                max_size=32768,
                compression=None,
                ping_interval=20,
                ping_timeout=15,
            ) as sock:
                received = time.monotonic()
                while not stop.is_set():
                    mono = time.monotonic()
                    if pending is not None and pending.done():
                        done, pending = pending, None
                        try:
                            batch = done.result()
                        except FeedDenied:
                            notice("交易所拒绝或限制备用行情，已停止订阅")
                            return
                        except (ValueError, OSError) as err:
                            next_batch = mono + max(10, getattr(err, "wait", 10))
                            notice("备用行情不可用，等待有效推送")
                        else:
                            for q in batch.values():
                                if not stop.is_set() and 0 <= millis() - q["ts"] <= 6000:
                                    on_tick(q, "REST")
                    if stop.is_set():
                        return
                    if mono - received > 12:
                        raise FeedError("行情长时间无有效更新")
                    # One public batch in flight at most. The socket stays
                    # responsive during slow OS proxy discovery and TLS setup.
                    if pending is None and mono - received >= 2 and mono >= next_batch:
                        pending = pool.submit(ticker_batch)
                        next_batch = mono + 12
                    try:
                        item = json.loads(sock.recv(timeout=0.4))
                    except TimeoutError:
                        continue
                    s = names.get(item.get("stream"))
                    if s is None:
                        raise FeedError("行情来源与订阅不一致")
                    try:
                        quote = parse_stream(item.get("data"), s, millis())
                    except ValueError:
                        # A stale or malformed ticker must not cut the other 15 feeds.
                        notice(s + " 报价未通过校验，已舍弃")
                        continue
                    if not 0 <= millis() - quote["ts"] <= 6000:
                        continue
                    received, delay = time.monotonic(), 2
                    on_tick(quote, "WebSocket")
        except Exception as exc:
            if stop.is_set():
                return
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code in (403, 418, 429, 451):
                notice("交易所拒绝或限制行情订阅，请核实资格与频率")
                return
            if pending is None and time.monotonic() < next_batch:
                stop.wait(delay)
                delay = min(60, delay * 2)
                continue
            notice("正在尝试币安批量报价")
            try:
                if pending is not None:
                    done, pending = pending, None
                    fallback = {s: q for s, q in done.result().items() if 0 <= millis() - q["ts"] <= 6000}
                else:
                    fallback = ticker_batch()
                for quote in fallback.values():
                    if not stop.is_set():
                        on_tick(quote, "REST")
            except FeedDenied:
                notice("交易所拒绝或限制备用行情，已停止订阅")
                return
            except (ValueError, OSError) as err:
                delay = max(delay, getattr(err, "wait", 10))
                notice("公开行情不可用，成交已暂停")
            stop.wait(delay)
            delay = min(60, delay * 2)


def check_row(row, start):
    if (
        not isinstance(row, list)
        or len(row) != 12
        or type(row[0]) is not int
        or type(row[6]) is not int
        or row[0] != midnight(start)
        or row[6] != row[0] + SPAN - 1
        or type(row[8]) is not int
        or row[8] <= 0
    ):
        raise FeedError("日线时刻、成交笔数或字段数不正确")
    try:
        values = [float(row[i]) for i in (1, 2, 3, 4, 5, 7, 9, 10)]
    except (ValueError, TypeError, OverflowError):
        raise FeedError("日线字段无法解析") from None
    o, h, lo, c, qty, turnover, take_qty, take_value = values
    if (
        not all(type(row[i]) is str for i in (1, 2, 3, 4, 5, 7, 9, 10))
        or not all(math.isfinite(n) and n >= 0 for n in values)
        or not (
            0 < lo <= min(o, c) <= max(o, c) <= h
            and qty > 0
            and turnover > 0
            and take_qty <= qty
            and take_value <= turnover
        )
    ):
        raise FeedError("日线价格或成交量不合理")
    return row


def validate_daily(obj, day, previous):
    if (
        not isinstance(obj, dict)
        or obj.get("date") != str(day)
        or obj.get("source") != PUBLIC + "klines"
        or obj.get("previous") != previous
        or type(obj.get("verified_ms")) is not int
        or obj["verified_ms"] < midnight(day + DAY)
        or set(obj.get("data", {})) != set(SYMBOLS)
    ):
        raise FeedError("归档来源、收盘时间或前序校验失败")
    for row in obj["data"].values():
        check_row(row, day)


def archived(folder=HISTORY, *, through=None):
    """Immutable contiguous multi-symbol days. A crash can only leave a complete prefix."""
    previous, day = "binance-spot-1d/v1", ANCHOR
    for p in sorted((folder / "days").glob("*.json")):
        if through is not None and day >= through:
            break
        if p.is_symlink() or not p.name.startswith(str(day) + "_") or p.stat().st_size > 64000:
            raise FeedError("日线缺失、重复或路径不安全")
        raw = p.read_bytes()
        if p.name != f"{day}_{digest(raw)}.json":
            raise FeedError("日线校验未通过")
        obj = json.loads(raw)
        validate_daily(obj, day, previous)
        previous = digest(raw)
        yield day, obj["data"], previous
        day += DAY
    if through is not None and day != through:
        raise FeedError("缺少完整收盘日线")


def _range(symbol, start, end, fetch):
    rows = fetch(
        "klines",
        symbol=symbol,
        interval="1d",
        startTime=midnight(start),
        endTime=midnight(end) - 1,
        limit=(end - start).days,
    )
    if not isinstance(rows, list) or len(rows) != (end - start).days:
        raise FeedError("待补齐 " + symbol + " 已收盘日线")
    return [check_row(value, start + i * DAY) for i, value in enumerate(rows)]


def sync(folder=HISTORY, *, fetch=public, now=millis, stopped=lambda: False):
    """Only use the fully closed UTC day set. Never write into the frozen training inbox."""
    folder = Path(folder)
    with exclusive(folder):
        stamp = clock(fetch, now)
        end = min(utc_day(stamp), utc_day(now()))
        day, previous, added = ANCHOR, "binance-spot-1d/v1", 0
        for d, _, previous in archived(folder):
            day = d + DAY
        if day > end:
            raise FeedError("服务器时钟早于本地已验证数据")
        (folder / "days").mkdir(exist_ok=True)
        while day < end:
            if stopped():
                raise InterruptedError
            last = min(end, day + 500 * DAY)
            rows = {}
            with ThreadPoolExecutor(max_workers=3) as executor:
                pool = {executor.submit(_range, s, day, last, fetch): s for s in SYMBOLS}
                try:
                    for done in as_completed(pool):
                        if stopped():
                            raise InterruptedError
                        rows[pool[done]] = done.result()
                finally:
                    for task in pool:
                        task.cancel()
            for i in range((last - day).days):
                if stopped():
                    raise InterruptedError
                obj = dict(
                    date=str(day),
                    previous=previous,
                    source=PUBLIC + "klines",
                    verified_ms=stamp,
                    data={s: rows[s][i] for s in SYMBOLS},
                )
                validate_daily(obj, day, previous)
                raw = encode(obj)
                previous = digest(raw)
                publish(folder / "days" / f"{day}_{previous}.json", raw)
                day += DAY
                added += 1
        return dict(
            end=str(end),
            added=added,
            days=(end - ANCHOR).days,
            symbols=len(SYMBOLS),
            sha=previous,
            verified_ms=stamp,
        )


if __name__ == "__main__":
    print(json.dumps(sync()))
