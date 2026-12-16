"""Evaluate fixed low-turnover candidates with the local spot paper broker."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from events.store import Store
from execution.broker import fill
from risk.limits import equity
from strategy.ensemble import ema

HOUR = 3600
DAY = 86400
SYMBOLS = ("BTC", "ETH")
CANDIDATES = ("channel", "filtered_channel", "ema_trend")
BREADTH_CANDIDATES = ("breadth_entry", "breadth_exit", "breadth_both")
RULE_CANDIDATES = CANDIDATES + BREADTH_CANDIDATES
DEFAULT_ARTIFACTS = ROOT / "artifacts" / "dec09-low-frequency"


def no_network(event, _args):
    if event.startswith("socket."):
        raise RuntimeError("This research replay uses only local public archives")


def utc(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hourly_bars(path):
    with zipfile.ZipFile(path) as archive:
        member, = archive.namelist()
        with archive.open(member) as stream:
            for row in csv.reader(TextIOWrapper(stream, encoding="utf-8")):
                start, end = int(row[0]), int(row[6])
                unit = 1_000_000 if start > 100_000_000_000_000 else 1_000
                opening = start // unit
                if start % (HOUR * unit) or end + 1 != start + HOUR * unit:
                    raise ValueError(f"Invalid hour boundary in {path.name}")
                opening_price, high, low, close = map(float, row[1:5])
                if not all(map(math.isfinite, (opening_price, high, low, close))) or not (
                    0 < low <= min(opening_price, close) <= max(opening_price, close) <= high
                ):
                    raise ValueError(f"Invalid OHLC in {path.name}")
                yield opening + HOUR, high, low, close


def load_market(directory, start, end):
    manifest = json.loads((directory / "data-manifest.json").read_text("utf-8"))
    checksums = {item["url"]: item["sha256"] for item in manifest}
    verified = {}
    market = {}
    for symbol in SYMBOLS:
        history = {}
        for path in sorted(directory.glob(f"{symbol}USDT-1h-*.zip")):
            url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}USDT/1h/{path.name}"
            checksum = digest(path.read_bytes())
            if checksum != checksums.get(url):
                raise ValueError(f"Unverified archive {path.name}")
            verified[path.name] = checksum
            for ts, high, low, close in hourly_bars(path):
                if not start < ts <= end:
                    continue
                if ts in history:
                    raise ValueError(f"Duplicate {symbol} hour {ts}")
                history[ts] = (high, low, close)
        if len(history) != (end - start) // HOUR or set(history) != set(range(start + HOUR, end + 1, HOUR)):
            raise ValueError(f"Incomplete {symbol} hourly tape")
        market[symbol] = history
    return market, verified


def closed_daily_signals(market, start, end):
    """Each key is the close time of the last complete UTC day in its inputs."""
    result = defaultdict(dict)
    market_states = defaultdict(dict)
    for symbol, history in market.items():
        daily = []
        for ts in range(start + DAY, end + 1, DAY):
            candles = [history[hour] for hour in range(ts - DAY + HOUR, ts + 1, HOUR)]
            high, low, close = max(bar[0] for bar in candles), min(bar[1] for bar in candles), candles[-1][2]
            if len(daily) >= 50:
                prior_high = max(day[0] for day in daily[-20:])
                prior_low = min(day[1] for day in daily[-10:])
                closes = [day[2] for day in daily] + [close]
                mean50 = sum(closes[-50:]) / 50
                ema20, ema50 = ema(closes, 20), ema(closes, 50)
                result[ts][symbol] = {
                    "channel": (close > prior_high, close < prior_low),
                    "filtered_channel": (close > prior_high and close > mean50, close < prior_low),
                    "ema_trend": (ema20 > ema50 and close > ema50, ema20 <= ema50 or close < ema50),
                }
                if len(closes) >= 55:
                    earlier_mean = sum(closes[-55:-5]) / 50
                    market_states[ts][symbol] = (close > mean50 and mean50 > earlier_mean, close <= mean50)
            daily.append((high, low, close))
    for timestamp, states in market_states.items():
        if not all(symbol in states for symbol in SYMBOLS):
            continue
        both_rising = all(states[symbol][0] for symbol in SYMBOLS)
        both_weak = all(states[symbol][1] for symbol in SYMBOLS)
        for signals in result[timestamp].values():
            entry, exit_ = signals["filtered_channel"]
            signals.update(breadth_entry=(entry and both_rising, exit_),
                           breadth_exit=(entry, exit_ or both_weak),
                           breadth_both=(entry and both_rising, exit_ or both_weak))
    return result


def state_for(store, balance, fee):
    state = {"id": store.db.execute("INSERT INTO challenges(state) VALUES('{}')").lastrowid,
             "cash": balance, "positions": {}, "config": {"fee": fee, "execution": "paper"},
             "fees": 0., "slippage": 0., "realized": 0.}
    return state


def replay(market, signals, start, end, arm, plan, slip_pct):
    balance = float(plan["each_period_starts_with_usdt"])
    fee = float(plan["fees_per_side_pct"])
    exposure = float(plan["initial_notional_per_symbol_pct_nav"]) / 100
    floor = 1 - float(plan["protective_stop_from_fill_pct"]) / 100
    slip = slip_pct / 100
    peak, drawdown, exposed_hours = balance, 0., 0
    pending = {}
    for symbol in SYMBOLS:
        if arm == "hold" or (arm in RULE_CANDIDATES and signals[start][symbol][arm][0]):
            pending[symbol] = ("BUY", start, "起始信号")
    with TemporaryDirectory(prefix="smat-daily-paper-") as tmp, ExitStack() as cleanup:
        store = Store(Path(tmp) / "paper.sqlite")
        conn = cleanup.enter_context(closing(store.db))
        state = state_for(store, balance, fee)
        for ts in range(start + HOUR, end + 1, HOUR):
            state["t"] = ts
            positions = state["positions"]
            prices = {s: market[s][ts][2] for s in SYMBOLS}
            for symbol, position in positions.items():
                position["price"] = prices[symbol]
            nav_before = equity(state)
            peak = max(peak, nav_before)
            drawdown = max(drawdown, 100 * (1 - nav_before / peak))
            executed = set()
            for symbol, (side, issued, reason) in sorted(pending.items(), key=lambda item: item[1][0] == "BUY"):
                if ts != issued + HOUR:
                    raise ValueError("Order was not filled on the next hourly close")
                if ts == end and side == "BUY":
                    continue
                amount = min(nav_before * exposure, state["cash"] / (1 + fee / 100)) if side == "BUY" else 0.
                fill(store, state, symbol, side, {"price": prices[symbol], "slip": slip}, amount, reason,
                     order_tag={"decision_ts": issued})
                executed.add(symbol)
            pending.clear()
            if ts == end:
                for symbol in list(positions):
                    fill(store, state, symbol, "SELL", {"price": prices[symbol], "slip": slip}, 0.,
                         "预定窗口收盘", order_tag={"decision_ts": end - HOUR})
            elif arm in RULE_CANDIDATES:
                daily = signals.get(ts)
                for symbol in SYMBOLS:
                    if symbol in positions:
                        if prices[symbol] <= positions[symbol]["entry"] * floor:
                            pending[symbol] = ("SELL", ts, "每小时保护性止损")
                        elif daily and daily[symbol][arm][1]:
                            reason = "日线退出"
                            if arm in ("breadth_exit", "breadth_both") and not daily[symbol]["filtered_channel"][1]:
                                reason = "BTC 与 ETH 同步转弱退出"
                            pending[symbol] = ("SELL", ts, reason)
                    elif daily and symbol not in executed and daily[symbol][arm][0]:
                        pending[symbol] = ("BUY", ts, "日线入场")
            nav = equity(state)
            peak = max(peak, nav)
            drawdown = max(drawdown, 100 * (1 - nav / peak))
            exposed_hours += bool(positions)
        conn.commit()
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        fills = list(reversed(store.entries("fills", state["id"])))
        events = [{"utc": datetime.fromtimestamp(row["t"], UTC).isoformat(),
                   "symbol": row["symbol"], **row["data"]} for row in fills]
        assert not state["positions"] and not pending
        assert all(datetime.fromisoformat(e["utc"]).timestamp() - e["decision_ts"] == HOUR for e in events)
        net = state["cash"] - balance
        gross = sum((1 if row["side"] == "SELL" else -1) * row["qty"] * row["reference"] for row in events)
        assert math.isclose(net, gross - state["fees"] - state["slippage"], abs_tol=1e-7)
        assert math.isclose(net, state["realized"], abs_tol=1e-7)
        return {
            "net_pct": 100 * net / balance, "nav_usdt": state["cash"], "net_usdt": net,
            "gross_usdt": gross, "fees_usdt": state["fees"], "slippage_usdt": state["slippage"],
            "max_drawdown_pct": drawdown, "active_hours": exposed_hours,
            "fills": len(fills), "integrity_check": "ok", "ledger": events,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_ARTIFACTS / "experiment-plan.json")
    parser.add_argument("--market-dir", type=Path, default=DEFAULT_ARTIFACTS / "market")
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACTS / "results.json")
    args = parser.parse_args()
    sys.addaudithook(no_network)
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    candidates = tuple(plan.get("candidate_ids", CANDIDATES))
    if not candidates or len(set(candidates)) != len(candidates) or set(candidates) - set(RULE_CANDIDATES):
        raise ValueError("Unknown or duplicated research strategy IDs")
    start = utc(plan["warmup_start_utc"])
    ranges = plan["fixed_periods_utc"]
    market, archives = load_market(args.market_dir, start, utc(ranges[-1][1]))
    signals = closed_daily_signals(market, start, utc(ranges[-1][1]))
    rows = {}
    for first, last in ranges:
        result = {}
        for arm in ("cash", "hold", *candidates):
            base = replay(market, signals, utc(first), utc(last), arm, plan, plan["base_slippage_per_side_pct"])
            stress = replay(market, signals, utc(first), utc(last), arm, plan, plan["stress_slippage_per_side_pct"])
            result[arm] = {"base": base, "stress": stress}
            print(f"{first}..{last} {arm}: net {base['net_pct']:+.3f}%, "
                  f"max DD {base['max_drawdown_pct']:.3f}%, fills={base['fills']}, "
                  f"stress {stress['net_pct']:+.3f}%", flush=True)
        rows[first] = result
    gate = float(plan["risk_gate_max_drawdown_pct"])
    passes = {
        arm: all(period[arm]["base"]["net_usdt"] > 0 and period[arm]["base"]["fills"] >= 2
                 and period[arm]["base"]["max_drawdown_pct"] <= gate for period in rows.values())
        and sum(period[arm]["stress"]["net_usdt"] for period in rows.values()) > 0
        for arm in candidates
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"plan_sha256": digest(plan_bytes), "archives_sha256": archives,
                   "source_sha256": digest(Path(__file__).read_bytes()), "plan": plan,
                   "by_window": rows, "historical_gate_passed": passes}, stream,
                  ensure_ascii=False, indent=2, allow_nan=False)
    print("Historical gates:", passes)


if __name__ == "__main__":
    main()
