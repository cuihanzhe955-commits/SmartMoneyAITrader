"""Anonymous execution-cost evidence from the local, reconciled Spot Demo journal.

Only order receipts can contribute observed commissions. No derived label
has order authority. Old or unrelated orders are not a five-minute target.
"""

import json
import re
from contextlib import closing
from decimal import Decimal

from scripts.spot_demo_feedback_capture import readonly
from scripts.spot_demo_ledger import CLOSED, ZERO, DemoError, dec
from scripts.spot_demo_market import SYMBOLS

TOLERANCE = Decimal("0.0000001")


def ensure(valid):
    if not valid:
        raise ValueError("不能验证这批模拟成交，不用于学习")


def execution_evidence(root, begin, until):
    """Post-hoc receipt diagnostics for intents submitted inside this interval.

    Restrict to the one matching official owner; never send the ID to the
    caller. Timestamps refer to trades, not to when a late receipt arrived.
    """
    ensure(type(begin) is int and type(until) is int and 0 < begin <= until)
    with closing(readonly(root / "simulated.sqlite3")) as db:
        db.execute("BEGIN")
        owners = db.execute(
            """
            SELECT DISTINCT owner FROM cycles WHERE owner GLOB 'demo.*'
            AND started<=? AND deadline>?
            """,
            (until, begin),
        ).fetchall()
        ensure(len(owners) == 1)
        rows = db.execute(
            """
            SELECT sym, side, ts, qty, px, status, evidence FROM intents
            WHERE owner=? AND ts BETWEEN ? AND ? ORDER BY ts,rowid
            """,
            (owners[0][0], begin, until),
        ).fetchall()
    return receipt_metrics(rows, until, begin=begin)


def receipt_metrics(rows, until, *, begin=0):
    try:
        return _metrics(rows, until, begin=begin)
    except (KeyError, IndexError, TypeError, ArithmeticError, DemoError, ValueError, RecursionError):
        # Even the key that caused a parser failure is not a safe report field.
        raise ValueError("不能验证这批模拟成交，不用于学习") from None


def _metrics(rows, until, *, begin):
    orders, fills = set(), set()
    filled = partial = uncertain = empty = late = early = unpriced = 0
    direct_fee = base_value = total = ZERO
    for row in rows:
        if row["evidence"] is None:
            uncertain += 1
            continue
        s = row["sym"]
        p = json.loads(row["evidence"])
        ensure(s in SYMBOLS and row["side"] in ("BUY", "SELL") and row["status"] in CLOSED)
        ensure(p["environment"] == "spot_demo" and type(p["order"]) is int and p["order"] >= 0)
        ensure((s, p["order"]) not in orders)
        orders.add((s, p["order"]))
        ensure(isinstance(p["trades"], list) and len(p["trades"]) < 1000 and isinstance(p["fees"], dict))
        requested, limit = dec(row["qty"], True), dec(row["px"], True)
        units, quote = ZERO, ZERO
        fees = {}
        volume, direct, base = ZERO, ZERO, ZERO
        for trade in p["trades"]:
            ensure(type(trade["id"]) is int and trade["id"] >= 0 and (s, trade["id"]) not in fills)
            fills.add((s, trade["id"]))
            ensure(type(trade["ts"]) is int and trade["ts"] >= row["ts"] - 5000)
            px, qty, value = (dec(trade[k], True) for k in ("price", "qty", "quote"))
            ensure(px <= limit if row["side"] == "BUY" else px >= limit)
            ensure(abs(px * qty - value) <= TOLERANCE)
            asset, amount = trade["asset"], dec(trade["commission"])
            ensure(isinstance(asset, str) and re.fullmatch("[A-Z0-9]{1,20}", asset))
            fees[asset] = fees.get(asset, ZERO) + amount
            units += qty
            quote += value
            if trade["ts"] < begin:
                early += 1
                continue
            if trade["ts"] > until:
                late += 1
                continue
            volume += value
            if asset == "USDT":
                direct += amount
            elif asset == s[:-4]:
                # Equivalent at this fill, separately from billed USDT.
                base += amount * px
            elif amount:
                unpriced += 1
        ensure(units == dec(p["qty"]) <= requested and abs(quote - dec(p["quote"])) <= TOLERANCE)
        ensure(fees == {asset: dec(amount) for asset, amount in p["fees"].items()})
        ensure(row["status"] != "FILLED" or units == requested)
        ensure(row["status"] != "REJECTED" or not units)
        if not units:
            empty += 1
        elif units < requested:
            partial += 1
        else:
            filled += 1
        total += volume
        direct_fee += direct
        base_value += base
    # No zero imputation for unconfirmed orders, unknown fee currencies, or a
    # late execution. Without an order-bound book, slippage is not observable.
    ready = bool(total) and not (uncertain or unpriced or early or late)
    return {
        "intents": len(rows),
        "filled_orders": filled,
        "terminal_partial": partial,
        "pending_reconciliation": uncertain,
        "terminal_empty": empty,
        "matched_trades": len(fills) - late - early,
        "after_window_trades": late,
        "before_window_trades": early,
        "unvalued_fees": unpriced,
        "observed_fee_bp": float((direct_fee + base_value) * 10000 / total) if ready else None,
        "billed_usdt_bp": float(direct_fee * 10000 / total) if ready else None,
        "base_fee_equivalent_bp": float(base_value * 10000 / total) if ready else None,
        "observed_slippage_bp": None,
    }
