"""Validate and normalize Binance Spot 24-hour quotes."""

import math
import re
from collections.abc import Sequence


_SYMBOL = re.compile(r"[A-Z0-9]+USDT")
_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_MAX_AGE_MS = 20_000
_MAX_FUTURE_MS = 2_000
_REST_FIELDS = {
    "bid": "bidPrice",
    "ask": "askPrice",
    "bid_qty": "bidQty",
    "ask_qty": "askQty",
    "last": "lastPrice",
    "quote_volume": "quoteVolume",
}
_STREAM_FIELDS = {
    "symbol": "s",
    "bidPrice": "b",
    "askPrice": "a",
    "bidQty": "B",
    "askQty": "A",
    "lastPrice": "c",
    "quoteVolume": "q",
    "closeTime": "C",
}


def _timestamp(value, now_ms, max_age_ms, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"{field}须为非负毫秒整数")
    if not now_ms - max_age_ms <= value <= now_ms + _MAX_FUTURE_MS:
        raise ValueError(f"{field}超出允许的时间范围")
    return value


def _positive_decimal(value, field):
    if not isinstance(value, str) or _DECIMAL.fullmatch(value) is None:
        raise ValueError(f"{field}须为普通十进制字符串")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field}须为有限正数")
    return number


def parse_tickers(raw, symbols, now_ms, *, max_age_ms=20_000):
    """Return a snapshot per requested symbol from a full 24-hour response."""
    if not isinstance(symbols, Sequence) or isinstance(symbols, (str, bytes, bytearray)):
        raise ValueError("请求标的须为非空序列")
    expected = tuple(symbols)
    if not expected or any(
        not isinstance(symbol, str) or _SYMBOL.fullmatch(symbol) is None for symbol in expected
    ):
        raise ValueError("请求标的须为大写 ASCII 字母数字组成的 USDT 交易对")
    if len(set(expected)) != len(expected):
        raise ValueError("请求标的重复")
    if type(now_ms) is not int or now_ms < 0:
        raise ValueError("当前时间须为非负毫秒整数")
    if type(max_age_ms) is not int or not 1 <= max_age_ms <= _MAX_AGE_MS:
        raise ValueError("允许的最大延迟须为 1 至 20000 毫秒整数")

    rows = [raw] if isinstance(raw, dict) and len(expected) == 1 else raw
    if not isinstance(rows, list):
        raise ValueError("行情响应格式无效")

    expected_set = set(expected)
    snapshots = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("行情条目格式无效")
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or symbol not in expected_set:
            raise ValueError("行情包含未请求标的")
        if symbol in snapshots:
            raise ValueError("行情包含重复标的")
        snapshot = {"symbol": symbol}
        for key, field in _REST_FIELDS.items():
            snapshot[key] = _positive_decimal(row.get(field), field)
        # Optional rolling change, in percentage points. It never enters the model or fill price.
        percent = row.get("priceChangePercent")
        if isinstance(percent, str) and re.fullmatch(r"-?[0-9]{1,12}(?:\.[0-9]{1,16})?", percent):
            if float(percent) >= -100:
                snapshot["change_pct"] = float(percent)
        if snapshot["bid"] >= snapshot["ask"]:
            raise ValueError("买价须低于卖价")
        snapshot["ts"] = _timestamp(row.get("closeTime"), now_ms, max_age_ms, "收盘时间")
        snapshots[symbol] = snapshot
    if len(snapshots) != len(expected):
        raise ValueError("行情缺少请求标的")
    return snapshots


def parse_stream(raw, symbol, now_ms):
    """Return one snapshot from a Binance Spot @ticker payload."""
    if not isinstance(raw, dict) or raw.get("e") != "24hrTicker":
        raise ValueError("行情事件格式无效")
    row = {field: raw.get(key) for field, key in _STREAM_FIELDS.items()}
    row["priceChangePercent"] = raw.get("P")
    snapshots = parse_tickers(row, [symbol], now_ms)
    _timestamp(raw.get("E"), now_ms, _MAX_AGE_MS, "事件时间")
    return snapshots[symbol]
