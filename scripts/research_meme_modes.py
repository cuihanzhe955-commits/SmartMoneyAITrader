"""Offline, UTC-closed hourly paper research across spot and USD-M perpetuals."""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import sys
import zipfile
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.research_daily_paper import DAY, HOUR, digest, no_network, utc

DEFAULT_PLAN = ROOT / "artifacts" / "dec09-meme-multimode" / "plan.json"
MODES = ("spot_long", "perp_long_short", "spot_perp_hedge", "hedged_hold")
PRICE_KINDS = ("spot", "perp", "mark")


def funding_clock(raw_millis):
    hour_millis = HOUR * 1000
    scheduled = ((raw_millis + hour_millis // 2) // hour_millis) * hour_millis
    # Apply boundary settlements before fills, even if the archive clock jitters.
    return scheduled if abs(raw_millis - scheduled) <= 15_000 else raw_millis


def read_rows(path):
    with zipfile.ZipFile(path) as archive:
        member, = archive.namelist()
        with archive.open(member) as stream:
            rows = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig"))
            first = next(rows)
            if first[0].isdigit():
                yield first
            elif first[0] not in ("open_time", "openTime", "calc_time"):
                raise ValueError(f"Unknown header in {path.name}: {first[0]}")
            yield from rows


def closed_bar(row, multiplier):
    opened, closed = int(row[0]), int(row[6])
    scale = 1_000_000 if opened >= 100_000_000_000_000 else 1_000
    if opened % (HOUR * scale) or closed + 1 != opened + HOUR * scale:
        raise ValueError(f"Invalid hourly boundary: {opened}, {closed}")
    opening, high, low, close = (float(v) / multiplier for v in row[1:5])
    if not (0 < low <= min(opening, close) <= max(opening, close) <= high < math.inf):
        raise ValueError("Invalid bar prices")
    return opened // scale + HOUR, (high, low, close)


def verified_archive(directory, record, url):
    path = (directory / record["file"]).resolve()
    if not path.is_relative_to(directory.resolve()) or record["url"] != url:
        raise ValueError(f"Unexpected archive location: {record['file']}")
    if digest(path.read_bytes()) != record["sha256"]:
        raise ValueError(f"Archive checksum mismatch: {path.name}")
    return path


def expected_url(asset, kind, month):
    base = "https://data.binance.vision/data/"
    ticker = asset["spot" if kind == "spot" else "perp"]
    if kind == "funding":
        return f"{base}futures/um/monthly/fundingRate/{ticker}/{ticker}-fundingRate-{month}.zip"
    prefix = "spot/monthly" if kind == "spot" else "futures/um/monthly"
    folder = "markPriceKlines" if kind == "mark" else "klines"
    return f"{base}{prefix}/{folder}/{ticker}/1h/{ticker}-1h-{month}.zip"


@dataclass(frozen=True)
class Market:
    bars: dict
    funding: tuple


def load_markets(directory, assets, warmup, end, months):
    manifest = json.loads((directory / "data-manifest.json").read_text("utf-8"))
    daily = [r for r in manifest if r.get("cadence") == "daily"]
    records = {(r["symbol"], r["kind"], r["month"]): r for r in manifest if r not in daily}
    if len(records) + len(daily) != len(manifest):
        raise ValueError("Duplicate archive manifest entry")
    expected = set(range(warmup + HOUR, end + 1, HOUR))
    markets, proofs = {}, {}
    for symbol, asset in assets.items():
        bars = {kind: {} for kind in PRICE_KINDS}
        funding = {}
        for month in months:
            for kind in (*PRICE_KINDS, "funding"):
                record = records[symbol, kind, month]
                path = verified_archive(directory, record, expected_url(asset, kind, month))
                proofs[record["url"]] = record["sha256"]
                if kind == "funding":
                    for row in read_rows(path):
                        millis, interval, rate = int(row[0]), int(row[1]), float(row[2])
                        if not (0 < interval <= 8 and math.isfinite(rate) and abs(rate) < 1):
                            raise ValueError(f"Invalid funding event: {row}")
                        if warmup * 1000 < millis <= end * 1000:
                            if millis in funding:
                                raise ValueError(f"Duplicate funding event: {symbol} {millis}")
                            funding[millis] = (interval, rate)
                else:
                    paths = [path]
                    for supplement in daily:
                        if (supplement["symbol"], supplement["kind"], supplement["month"]) != (symbol, kind, month):
                            continue
                        if kind != "mark" or not supplement["date"].startswith(month + "-"):
                            raise ValueError("Unexpected supplemental daily archive")
                        name = f'{asset["perp"]}-1h-{supplement["date"]}.zip'
                        url = f'https://data.binance.vision/data/futures/um/daily/markPriceKlines/{asset["perp"]}/1h/{name}'
                        paths.append(verified_archive(directory, supplement, url))
                        proofs[url] = supplement["sha256"]
                    for source in paths:
                        for row in read_rows(source):
                            t, bar = closed_bar(row, 1 if kind == "spot" else asset["multiplier"])
                            if t in expected:
                                if t in bars[kind]:
                                    raise ValueError(f"Duplicate candle: {symbol} {kind} {t}")
                                bars[kind][t] = bar
        for kind in PRICE_KINDS:
            if set(bars[kind]) != expected:
                raise ValueError(f"Missing {kind} candles for {symbol}")
        funding_times = sorted(funding)
        hour_ms, jitter_ms = HOUR * 1000, 30_000
        if (not funding_times
                or funding_times[0] - warmup * 1000 > funding[funding_times[0]][0] * hour_ms + jitter_ms
                or end * 1000 - funding_times[-1] > funding[funding_times[-1]][0] * hour_ms + jitter_ms):
            raise ValueError(f"Incomplete funding history for {symbol}")
        for previous, current in zip(funding_times, funding_times[1:]):
            interval = max(funding[previous][0], funding[current][0])
            if current - previous > interval * hour_ms + jitter_ms:
                raise ValueError(f"Missing {symbol} funding between {previous} and {current}")
        events = tuple((funding_clock(t), t, funding[t][1]) for t in funding_times)
        if len({event[0] for event in events}) != len(events):
            raise ValueError(f"Funding events collide on the modeled clock for {symbol}")
        markets[symbol] = Market(bars, events)
    return markets, proofs


def channel_signals(market, warmup, end):
    history, signals = [], {}
    for ts in range(warmup + DAY, end + 1, DAY):
        hours = [market.bars["spot"][t] for t in range(ts - DAY + HOUR, ts + 1, HOUR)]
        close = hours[-1][2]
        if len(history) >= 20:
            signals[ts] = (
                close > max(bar[0] for bar in history[-20:]),
                close < min(bar[1] for bar in history[-20:]),
                close < min(bar[1] for bar in history[-10:]),
                close > max(bar[0] for bar in history[-10:]),
            )
        history.append((max(bar[0] for bar in hours), min(bar[1] for bar in hours)))
    return signals


@dataclass(frozen=True)
class Leg:
    kind: str
    quantity: float
    reference: float
    entry: float
    collateral: float


def target_legs(mode, direction):
    if mode == "spot_long":
        return (("spot", 1),)
    if mode == "perp_long_short":
        return (("perp", direction),)
    return (("spot", 1), ("perp", -1))


class Ledger:
    def __init__(self, capital, fees, slip):
        self.capital = self.cash = self.peak = capital
        self.fees, self.slip = fees, slip
        self.positions = {}
        self.rows = []
        self.gross = self.funding = self.fee_paid = self.slippage = self.drawdown = 0.
        self.minimum_collateral_fraction = 1.

    def order(self, market, symbol, timestamp, mode, direction, amount, reason):
        specs = target_legs(mode, direction) if direction else ()
        if specs:
            quotes = []
            for kind, side in specs:
                reference = market.bars[kind][timestamp][2]
                fill = reference * (1 + side * self.slip)
                quotes.append((kind, side, reference, fill))
            # Match base-coin quantity across hedge legs, including 1,000-coin contracts.
            units = amount / sum(fill * (1 + self.fees[kind]) for kind, _, _, fill in quotes)
            self.positions[symbol] = [
                Leg(kind, units * side, reference, price, units * price)
                for kind, side, reference, price in quotes
            ]
            for leg in self.positions[symbol]:
                fee = abs(leg.quantity * leg.entry) * self.fees[leg.kind]
                self.cash -= leg.collateral + fee
                self.record_fill(symbol, timestamp, leg.kind, leg.quantity, leg.reference, leg.entry, fee, reason)
            if self.cash < -1e-8:
                raise ValueError("Paper order exceeded unallocated cash")
            return

        for leg in self.positions.pop(symbol):
            reference = market.bars[leg.kind][timestamp][2]
            signed_side = -1 if leg.quantity > 0 else 1
            fill = reference * (1 + signed_side * self.slip)
            fee = abs(leg.quantity * fill) * self.fees[leg.kind]
            self.cash += leg.collateral + leg.quantity * (fill - leg.entry) - fee
            self.gross += leg.quantity * (reference - leg.reference)
            self.record_fill(symbol, timestamp, leg.kind, -leg.quantity, reference, fill, fee, reason)

    def record_fill(self, symbol, timestamp, kind, quantity, reference, execution, fee, reason):
        self.fee_paid += fee
        self.slippage += abs(quantity * (execution - reference))
        self.rows.append(dict(event="fill", symbol=symbol, t=timestamp, instrument=kind,
                              quantity=quantity, reference=reference, execution=execution,
                              fee=fee, reason=reason))

    def apply_funding(self, market, symbol, millis, raw_millis, rate):
        if not any(leg.kind == "perp" for leg in self.positions.get(symbol, ())):
            return
        # The archive has no event mark, so use the latest completed hourly mark.
        mark = market.bars["mark"][(millis // (HOUR * 1000)) * HOUR][2]
        for leg in self.positions.get(symbol, ()):
            if leg.kind == "perp":
                flow = -leg.quantity * mark * rate
                self.cash += flow
                self.funding += flow
                self.rows.append(dict(event="funding", symbol=symbol, t_ms=millis, raw_t_ms=raw_millis,
                                      rate=rate, mark=mark, quantity=leg.quantity, flow_usdt=flow))

    def estimate_equity(self, markets, ts, check_intra_hour=False):
        nav = self.cash
        for symbol, legs in self.positions.items():
            for leg in legs:
                bars = markets[symbol].bars["mark" if leg.kind == "perp" else "spot"]
                high, low, close = bars[ts]
                nav += leg.collateral + leg.quantity * (close - leg.entry)
                if check_intra_hour and leg.kind == "perp":
                    adverse = low if leg.quantity > 0 else high
                    fraction = 1 + leg.quantity * (adverse - leg.entry) / leg.collateral
                    self.minimum_collateral_fraction = min(self.minimum_collateral_fraction, fraction)
                    if fraction <= 0:
                        raise ValueError(f"Perp collateral exhausted in {symbol} at {ts}; replay invalid")
        self.peak = max(self.peak, nav)
        self.drawdown = max(self.drawdown, 100 * (1 - nav / self.peak))
        return nav

    def summarize(self, hold_hours):
        net = self.cash - self.capital
        if self.positions or not math.isclose(net, self.gross + self.funding - self.fee_paid - self.slippage, abs_tol=1e-6):
            raise ValueError("Paper ledger did not reconcile")
        return dict(net_usdt=net, net_pct=100 * net / self.capital, end_nav_usdt=self.cash,
                    gross_price_usdt=self.gross, funding_usdt=self.funding,
                    fees_usdt=self.fee_paid, slippage_usdt=self.slippage,
                    max_drawdown_pct=self.drawdown, hours_with_positions=hold_hours,
                    minimum_perp_initial_collateral_fraction=self.minimum_collateral_fraction,
                    fills=sum(row["event"] == "fill" for row in self.rows), ledger=self.rows)


def desired_position(mode, legs, market, ts, rates, signals, stop_pct):
    if mode == "hedged_hold":
        return None if legs else (1, "固定持有对冲基准")
    if mode == "spot_perp_hedge":
        if legs and rates <= 0:
            return (0, "上次已结算资金费率非正")
        if not legs and rates > .0001:
            return (1, "上次已结算资金费率为正")
        return None
    if legs:
        leg, = legs
        mark_kind = "mark" if leg.kind == "perp" else "spot"
        price = market.bars[mark_kind][ts][2]
        side = 1 if leg.quantity > 0 else -1
        if side * (price / leg.entry - 1) <= -stop_pct:
            return (0, "小时收盘保护退出")
    if signals is None:
        return None
    long_in, short_in, long_out, short_out = signals
    if legs:
        if (legs[0].quantity > 0 and long_out) or (legs[0].quantity < 0 and short_out):
            return (0, "日线通道退出")
    elif long_in or (mode == "perp_long_short" and short_in):
        return (1 if long_in else -1, "日线通道入场")
    return None


def replay(markets, channels, start, end, plan, mode, slip):
    account = Ledger(plan["initial_usdt"], {k:v / 100 for k,v in plan["cost_pct_per_side"].items()}, slip / 100)
    rate_times = {s:[effective for effective, _, _ in m.funding] for s,m in markets.items()}
    observation_times = {s:[raw for _, raw, _ in m.funding] for s,m in markets.items()}
    indexes = {s:bisect.bisect_right(times, start * 1000) for s,times in rate_times.items()}
    pending, held_hours = {}, 0
    for ts in range(start, end + 1, HOUR):
        if ts > start:
            for symbol, market in markets.items():
                i = indexes[symbol]
                while i < len(market.funding) and market.funding[i][0] <= ts * 1000:
                    millis, raw_millis, rate = market.funding[i]
                    account.apply_funding(market, symbol, millis, raw_millis, rate)
                    i += 1
                indexes[symbol] = i
        nav = account.estimate_equity(markets, ts, check_intra_hour=ts > start)
        for symbol, (side, reason) in sorted(pending.items(), key=lambda item:item[1][0] != 0):
            if side == 0 or ts < end:
                amount = min(nav * plan["gross_allocation_per_asset_pct"] / 100, account.cash)
                if side == 0 or amount > 0:
                    account.order(markets[symbol], symbol, ts, mode, side, amount, reason)
        executed = set(pending)
        pending = {}
        if ts == end:
            for symbol in list(account.positions):
                account.order(markets[symbol], symbol, ts, mode, 0, 0, "预定窗口收盘")
        else:
            for symbol, market in markets.items():
                if symbol in executed:
                    continue
                latest = bisect.bisect_right(observation_times[symbol], ts * 1000) - 1
                if latest < 0:
                    raise ValueError(f"Missing funding warm-up for {symbol}")
                rate = market.funding[latest][2]
                decision = desired_position(mode, account.positions.get(symbol), market, ts, rate,
                                            channels[symbol].get(ts), plan["directional_stop_pct"] / 100)
                if decision is not None:
                    pending[symbol] = decision
        account.estimate_equity(markets, ts)
        held_hours += bool(account.positions)
    return account.summarize(held_hours)


def month_keys(first, last):
    start, end = utc(first), utc(last)
    from datetime import UTC, datetime
    return sorted({datetime.fromtimestamp(t, UTC).strftime("%Y-%m") for t in range(start, end, DAY)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--window", choices=("market-2025", "market-2026"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    raw_plan = args.plan.read_bytes()
    plan = json.loads(raw_plan)
    cohorts = [w for w in plan["evaluation_utc"] if not args.window or args.window == w["market"]]
    results = []
    for window in cohorts:
        warmup, start, end = (utc(window[k]) for k in ("warmup", "start", "end"))
        markets, proofs = load_markets(args.plan.parent / window["market"], plan["assets"], warmup, end,
                                       month_keys(window["warmup"], window["end"]))
        channels = {s: channel_signals(m, warmup, end) for s, m in markets.items()}
        arm_results = {}
        for mode in MODES:
            cases = {name: replay(markets, channels, start, end, plan, mode, slip)
                     for name, slip in plan["slippage_pct_per_side"].items()}
            arm_results[mode] = cases
            base = cases["base"]
            print(f"{window['start']} {mode} net={base['net_pct']:+.4f}% "
                  f"DD={base['max_drawdown_pct']:.4f}% fills={base['fills']} "
                  f"funding={base['funding_usdt']:+.4f} stress={cases['stress']['net_pct']:+.4f}%", flush=True)
        results.append({"window": window, "archives": proofs, "modes": arm_results})
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(plan_sha256=digest(raw_plan), source_sha256=digest(Path(__file__).read_bytes()),
                       windows=results), stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
