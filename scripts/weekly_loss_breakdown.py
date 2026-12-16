"""周度亏损归因纯计算辅助模块（仅使用 Python 标准库）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
import math
from typing import Any

_TOLERANCE = 1e-6
_SHORT_TRIP_MAX_DAYS = 14
_ALLOWED_SYMBOLS = frozenset({"BTCUSDT", "ETHUSDT"})


def _clean_zero(value: float) -> float:
    """消除浮点负零，确保 JSON 序列化输出整洁。"""
    return 0.0 if value == 0.0 else float(value)


def _require_mapping(obj: Any, field_name: str) -> Mapping[str, Any]:
    """校验对象为字典映射类型，否则抛出 ValueError。"""
    if not isinstance(obj, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    return obj


def _require_sequence(obj: Any, field_name: str) -> Sequence[Any]:
    """校验对象为非字符串的序列类型，否则抛出 ValueError。"""
    if isinstance(obj, (str, bytes, bytearray)) or not isinstance(obj, Sequence):
        raise ValueError(f"{field_name} must be a sequence")
    return obj


def _parse_iso_date(value: Any, field_name: str) -> date:
    """解析严格 YYYY-MM-DD 格式的 ISO 日期字符串。"""
    if (
        not isinstance(value, str)
        or len(value) != 10
        or value[4] != "-"
        or value[7] != "-"
    ):
        raise ValueError(f"{field_name} must be a YYYY-MM-DD ISO date string")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date for {field_name}: {value!r}") from exc


def _as_finite_float(value: Any, field_name: str) -> float:
    """校验并转换为有限浮点数，拒绝布尔值与 NaN/Inf。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _as_int(value: Any, field_name: str) -> int:
    """校验为整数类型（排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    return value


def _check_close(actual: float, expected: float, label: str) -> None:
    """校验两数值在 1e-6 容差内一致，否则抛出 ValueError。"""
    if abs(actual - expected) > _TOLERANCE:
        raise ValueError(
            f"{label} reconciliation failed: actual={actual}, expected={expected}"
        )


def _get_field(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    """安全读取必填字段，缺失时统一抛出 ValueError。"""
    if key not in mapping:
        raise ValueError(f"Missing required key {key!r} in {context}")
    return mapping[key]


def _extract_last_equity_date(equity: Any, start: str) -> date:
    """从 equity 序列提取最后一条权益日期。"""
    seq = _require_sequence(equity, f"windows[{start}].rules.stress.equity")
    if not seq:
        raise ValueError(f"windows[{start}].rules.stress.equity must not be empty")
    dates: list[date] = []
    for idx, item in enumerate(seq):
        entry = _require_mapping(
            item, f"windows[{start}].rules.stress.equity[{idx}]"
        )
        dates.append(
            _parse_iso_date(
                _get_field(
                    entry, "day", f"windows[{start}].rules.stress.equity[{idx}]"
                ),
                f"windows[{start}].rules.stress.equity[{idx}].day",
            )
        )
    return max(dates)


def _process_ledger(
    ledger: Any,
    start: str,
    last_equity_date: date,
) -> dict[str, Any]:
    """按日期顺序遍历签名台账，跟踪部分成交与再平衡直至平仓并统计归因指标。"""
    raw_rows = _require_sequence(ledger, f"windows[{start}].rules.stress.ledger")
    parsed_rows: list[tuple[date, int, str, float, float, float, float, float]] = []

    for idx, raw in enumerate(raw_rows):
        ctx = f"windows[{start}].rules.stress.ledger[{idx}]"
        row = _require_mapping(raw, ctx)
        row_day = _parse_iso_date(_get_field(row, "day", ctx), f"{ctx}.day")
        symbol = _get_field(row, "symbol", ctx)
        if not isinstance(symbol, str) or symbol not in _ALLOWED_SYMBOLS:
            raise ValueError(
                f"{ctx}.symbol must be one of {sorted(_ALLOWED_SYMBOLS)}"
            )
        units = _as_finite_float(_get_field(row, "units", ctx), f"{ctx}.units")
        if abs(units) <= _TOLERANCE:
            raise ValueError(f"{ctx}.units must be non-zero")
        price = _as_finite_float(_get_field(row, "price", ctx), f"{ctx}.price")
        reference = _as_finite_float(
            _get_field(row, "reference", ctx), f"{ctx}.reference"
        )
        if price < 0.0 or reference < 0.0:
            raise ValueError(f"{ctx}.price and {ctx}.reference must be non-negative")
        fee = _as_finite_float(_get_field(row, "fee", ctx), f"{ctx}.fee")
        slippage = _as_finite_float(
            _get_field(row, "slippage", ctx), f"{ctx}.slippage"
        )
        if fee < -_TOLERANCE or slippage < -_TOLERANCE:
            raise ValueError(f"{ctx}.fee and {ctx}.slippage must be non-negative")
        if "cash" in row:
            _as_finite_float(row["cash"], f"{ctx}.cash")
        parsed_rows.append(
            (row_day, idx, symbol, units, price, reference, fee, slippage)
        )

    # 同一天内保持原始成交顺序，跨天按日期升序排列
    parsed_rows.sort(key=lambda item: (item[0], item[1]))

    positions: dict[str, float] = {sym: 0.0 for sym in _ALLOWED_SYMBOLS}
    open_days: dict[str, date | None] = {sym: None for sym in _ALLOWED_SYMBOLS}
    trip_nets: dict[str, float] = {sym: 0.0 for sym in _ALLOWED_SYMBOLS}
    symbol_nets: dict[str, float] = {sym: 0.0 for sym in _ALLOWED_SYMBOLS}

    ledger_net = 0.0
    ledger_gross = 0.0
    ledger_fees = 0.0
    ledger_slip = 0.0

    trips = 0
    short_trips = 0
    short_net = 0.0
    signal_exits = 0
    signal_net = 0.0

    for row_day, _idx, symbol, units, price, reference, fee, slippage in parsed_rows:
        cash_delta = -(units * price + fee)
        gross_delta = -(units * reference)

        ledger_net += cash_delta
        ledger_gross += gross_delta
        ledger_fees += fee
        ledger_slip += slippage
        symbol_nets[symbol] += cash_delta

        prev_pos = positions[symbol]
        if abs(prev_pos) <= _TOLERANCE:
            if units < 0.0:
                raise ValueError(
                    f"Short inventory is not allowed for {symbol} on {row_day.isoformat()}"
                )
            open_days[symbol] = row_day
            trip_nets[symbol] = cash_delta
        else:
            trip_nets[symbol] += cash_delta

        new_pos = prev_pos + units
        if new_pos < -_TOLERANCE:
            raise ValueError(
                f"Negative inventory ({new_pos}) for {symbol} on {row_day.isoformat()}"
            )

        if abs(new_pos) <= _TOLERANCE:
            # 持仓完全归零，结束当前回合交易并归因统计
            positions[symbol] = 0.0
            open_day = open_days[symbol]
            if open_day is None:
                raise ValueError(f"Missing open day for {symbol}")
            completed_net = trip_nets[symbol]
            open_days[symbol] = None
            trip_nets[symbol] = 0.0

            trips += 1
            holding_days = (row_day - open_day).days
            if holding_days <= _SHORT_TRIP_MAX_DAYS:
                short_trips += 1
                short_net += completed_net
            if row_day < last_equity_date:
                signal_exits += 1
                signal_net += completed_net
        else:
            positions[symbol] = new_pos

    for symbol, pos in positions.items():
        if abs(pos) > _TOLERANCE:
            raise ValueError(
                f"Unclosed open inventory ({pos}) remaining for {symbol} in window {start}"
            )

    return {
        "fills": len(parsed_rows),
        "ledger_net": ledger_net,
        "ledger_gross": ledger_gross,
        "ledger_fees": ledger_fees,
        "ledger_slip": ledger_slip,
        "btc": symbol_nets["BTCUSDT"],
        "eth": symbol_nets["ETHUSDT"],
        "trips": trips,
        "short_trips": short_trips,
        "short_net": short_net,
        "signal_exits": signal_exits,
        "signal_net": signal_net,
    }


def _build_loss_row(start: str, window_raw: Any) -> dict[str, Any] | None:
    """校验单个窗口；若 rules.stress.net_usdt 为负则对账并返回亏损归因行。"""
    _parse_iso_date(start, "window start key")
    window = _require_mapping(window_raw, f"windows[{start}]")

    rules = _require_mapping(
        _get_field(window, "rules", f"windows[{start}]"), f"windows[{start}].rules"
    )
    base = _require_mapping(
        _get_field(rules, "base", f"windows[{start}].rules"),
        f"windows[{start}].rules.base",
    )
    stress = _require_mapping(
        _get_field(rules, "stress", f"windows[{start}].rules"),
        f"windows[{start}].rules.stress",
    )
    buy_hold = _require_mapping(
        _get_field(window, "buy_hold", f"windows[{start}]"),
        f"windows[{start}].buy_hold",
    )
    hold_stress = _require_mapping(
        _get_field(buy_hold, "stress", f"windows[{start}].buy_hold"),
        f"windows[{start}].buy_hold.stress",
    )

    stress_net = _as_finite_float(
        _get_field(stress, "net_usdt", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.net_usdt",
    )
    if stress_net >= 0.0:
        return None

    base_net = _as_finite_float(
        _get_field(base, "net_usdt", f"windows[{start}].rules.base"),
        f"windows[{start}].rules.base.net_usdt",
    )
    hold_net = _as_finite_float(
        _get_field(hold_stress, "net_usdt", f"windows[{start}].buy_hold.stress"),
        f"windows[{start}].buy_hold.stress.net_usdt",
    )
    gross_usdt = _as_finite_float(
        _get_field(stress, "gross_usdt", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.gross_usdt",
    )
    fees_usdt = _as_finite_float(
        _get_field(stress, "fees_usdt", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.fees_usdt",
    )
    slippage_usdt = _as_finite_float(
        _get_field(stress, "slippage_usdt", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.slippage_usdt",
    )
    drawdown_pct = _as_finite_float(
        _get_field(stress, "max_drawdown_pct", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.max_drawdown_pct",
    )
    expected_fills = _as_int(
        _get_field(stress, "fills", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.fills",
    )
    expected_trips = _as_int(
        _get_field(stress, "round_trips", f"windows[{start}].rules.stress"),
        f"windows[{start}].rules.stress.round_trips",
    )

    last_equity_date = _extract_last_equity_date(
        _get_field(stress, "equity", f"windows[{start}].rules.stress"), start
    )
    stats = _process_ledger(
        _get_field(stress, "ledger", f"windows[{start}].rules.stress"),
        start,
        last_equity_date,
    )

    # 全维度对账校验（容差 1e-6）
    if stats["fills"] != expected_fills:
        raise ValueError(
            f"Fill count mismatch in {start}: ledger={stats['fills']}, expected={expected_fills}"
        )
    if stats["trips"] != expected_trips:
        raise ValueError(
            f"Round trip count mismatch in {start}: ledger={stats['trips']}, expected={expected_trips}"
        )
    _check_close(stats["ledger_net"], stress_net, f"{start} net_usdt")
    _check_close(stats["ledger_gross"], gross_usdt, f"{start} gross_usdt")
    _check_close(stats["ledger_fees"], fees_usdt, f"{start} fees_usdt")
    _check_close(stats["ledger_slip"], slippage_usdt, f"{start} slippage_usdt")
    _check_close(
        gross_usdt - fees_usdt - slippage_usdt,
        stress_net,
        f"{start} gross - fees - slip",
    )
    _check_close(
        stats["btc"] + stats["eth"],
        stress_net,
        f"{start} btc + eth",
    )

    return {
        "start": start,
        "net": _clean_zero(stress_net),
        "base_net": _clean_zero(base_net),
        "gross": _clean_zero(gross_usdt),
        "fees": _clean_zero(fees_usdt),
        "slip": _clean_zero(slippage_usdt),
        "btc": _clean_zero(stats["btc"]),
        "eth": _clean_zero(stats["eth"]),
        "hold": _clean_zero(hold_net),
        "drawdown_pct": _clean_zero(drawdown_pct),
        "trips": stats["trips"],
        "short_trips": stats["short_trips"],
        "short_net": _clean_zero(stats["short_net"]),
        "signal_exits": stats["signal_exits"],
        "signal_net": _clean_zero(stats["signal_net"]),
    }


def attribute(windows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """对所有 stress 规则亏损窗口执行台账对账与归因分解，返回 JSON 安全的字典。"""
    window_map = _require_mapping(windows, "windows")
    for key in window_map:
        _parse_iso_date(key, "window start key")

    rows: list[dict[str, Any]] = []
    for start in sorted(window_map):
        row = _build_loss_row(start, window_map[start])
        if row is not None:
            rows.append(row)

    summary = {
        "losses": len(rows),
        "gross_losses": sum(1 for row in rows if row["gross"] < 0.0),
        "hold_losses": sum(1 for row in rows if row["hold"] < 0.0),
        "net": _clean_zero(sum(row["net"] for row in rows)),
        "gross": _clean_zero(sum(row["gross"] for row in rows)),
        "fees": _clean_zero(sum(row["fees"] for row in rows)),
        "slip": _clean_zero(sum(row["slip"] for row in rows)),
        "btc": _clean_zero(sum(row["btc"] for row in rows)),
        "eth": _clean_zero(sum(row["eth"] for row in rows)),
        "hold": _clean_zero(sum(row["hold"] for row in rows)),
        "trips": sum(row["trips"] for row in rows),
        "short_trips": sum(row["short_trips"] for row in rows),
        "short_net": _clean_zero(sum(row["short_net"] for row in rows)),
        "signal_exits": sum(row["signal_exits"] for row in rows),
        "signal_net": _clean_zero(sum(row["signal_net"] for row in rows)),
    }

    return {"windows": rows, "summary": summary}
