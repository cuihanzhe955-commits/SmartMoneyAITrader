"""Optional rule filters for historical paper experiments."""

from collections import Counter
from math import isfinite

from strategy.ensemble import ema
from strategy.rules import signal_exit_reason


MIN_BREAKOUT_RELATIVE_VOLUME = 1.25
RETEST_TOLERANCE = 0.002
RETEST_MIN_SECONDS = 2 * 60
RETEST_MAX_SECONDS = 12 * 60


def higher_timeframe_aligned(candles, timestamp):
    closes = [bar[4] for bar in candles if bar[0] <= timestamp and bar[0] % 900 == 0][-12:]
    return len(closes) == 12 and closes[-1] > closes[-5] and ema(closes, 4) > ema(closes, 12)


def round_trip_break_even(slip, fee_pct):
    fee = fee_pct / 100
    return (1 + slip) * (1 + fee) / ((1 - slip) * (1 - fee)) - 1


def observe_signal(streaks, symbol, bar, signal):
    if not signal:
        streaks.pop(symbol, None)
        return
    previous_bar, previous_signal, count = streaks.get(symbol, (None, None, 0))
    if bar == previous_bar and signal == previous_signal:
        return
    consecutive = previous_bar == bar - 60 and previous_signal == signal
    streaks[symbol] = (bar, signal, count + 1 if consecutive else 1)


class TurnoverPolicy:
    def __init__(self, cost_multiple=None, confirm_bars=1, *,
                 trend_filter=False, breakout_filter=False,
                 min_soft_hold_minutes=0, same_symbol_cooldown_minutes=0,
                 higher_timeframe_filter=False, retest_filter=False):
        if cost_multiple is not None and (not isfinite(cost_multiple) or cost_multiple < 1):
            raise ValueError("成本倍数必须为不小于 1 的有限值")
        if type(confirm_bars) is not int or confirm_bars < 1:
            raise ValueError("确认分钟数必须为正整数")
        for minutes in (min_soft_hold_minutes, same_symbol_cooldown_minutes):
            if type(minutes) is not int or minutes < 0:
                raise ValueError("持仓和再入场等待分钟数必须为非负整数")
        if retest_filter and not breakout_filter:
            raise ValueError("回踩确认需要先启用放量突破")
        self.cost_multiple = cost_multiple
        self.confirm_bars = confirm_bars
        self.trend_filter = trend_filter
        self.breakout_filter = breakout_filter
        self.min_soft_hold_seconds = min_soft_hold_minutes * 60
        self.same_symbol_cooldown_seconds = same_symbol_cooldown_minutes * 60
        self.higher_timeframe_filter = higher_timeframe_filter
        self.retest_filter = retest_filter
        self.retests = {}
        self.reentry_after = {}
        self.entries = {}
        self.exits = {}
        self.counts = Counter()

    def observe(self, ranked, positions, *, sold_symbols=(), timestamp=0):
        if self.same_symbol_cooldown_seconds:
            for symbol in sold_symbols:
                self.reentry_after[symbol] = timestamp + self.same_symbol_cooldown_seconds
        if self.confirm_bars == 1 and not self.retest_filter:
            return
        for metric in ranked:
            symbol, bar = metric["symbol"], metric["time"]
            held = symbol in positions
            if self.confirm_bars > 1:
                observe_signal(self.entries, symbol, bar, "BUY" if not held and metric["buy"] else "")
                observe_signal(self.exits, symbol, bar, signal_exit_reason(metric) if held else "")
            if self.retest_filter and symbol in self.retests:
                setup_bar, level = self.retests[symbol]
                if held or symbol in sold_symbols or bar - setup_bar > RETEST_MAX_SECONDS:
                    del self.retests[symbol]
                elif metric["price"] < level * (1 - RETEST_TOLERANCE):
                    del self.retests[symbol]
                    self.counts["retest_setups_invalidated"] += 1

    def allow_entry(self, metric, config, *, candles=()):
        self.counts["entry_checks"] += 1
        if self.confirm_bars > 1:
            _, _, count = self.entries.get(metric["symbol"], (None, None, 0))
            if count < self.confirm_bars:
                self.counts["entries_blocked_by_confirmation"] += 1
                return False
        if self.cost_multiple is not None:
            hurdle = self.cost_multiple * round_trip_break_even(metric["slip"], config["fee"])
            if metric["momentum"] <= hurdle:
                self.counts["entries_blocked_by_cost"] += 1
                return False
        if self.trend_filter and (metric["trend"] <= 0 or metric["ema9"] <= metric["ema21"]):
            self.counts["entries_blocked_by_trend"] += 1
            return False
        if self.breakout_filter and not self.retest_filter and (
            metric["breakout"] <= 0 or metric["relative"] < MIN_BREAKOUT_RELATIVE_VOLUME
        ):
            self.counts["entries_blocked_by_breakout"] += 1
            return False
        if self.same_symbol_cooldown_seconds:
            symbol = metric["symbol"]
            if metric["time"] < self.reentry_after.get(symbol, 0):
                self.counts["entries_blocked_by_reentry_cooldown"] += 1
                return False
            self.reentry_after.pop(symbol, None)
        if self.retest_filter and not self.retest_ready(metric, candles):
            return False
        if self.higher_timeframe_filter and not higher_timeframe_aligned(candles, metric["time"]):
            self.counts["entries_blocked_by_higher_timeframe"] += 1
            return False
        if self.retest_filter:
            del self.retests[metric["symbol"]]
            self.counts["retest_signals_confirmed"] += 1
        return True

    def retest_ready(self, metric, candles):
        symbol, timestamp = metric["symbol"], metric["time"]
        if len(candles) < 21 or candles[-1][0] != timestamp:
            self.counts["entries_blocked_by_retest_data"] += 1
            return False
        setup = self.retests.get(symbol)
        if setup is None:
            if metric["breakout"] > 0 and metric["relative"] >= MIN_BREAKOUT_RELATIVE_VOLUME:
                level = max(bar[2] for bar in candles[-21:-1])
                self.retests[symbol] = (timestamp, level)
                self.counts["retest_setups_armed"] += 1
        else:
            setup_bar, level = setup
            low = candles[-1][3]
            if (RETEST_MIN_SECONDS <= timestamp - setup_bar <= RETEST_MAX_SECONDS
                    and level * (1 - RETEST_TOLERANCE) <= low <= level * (1 + RETEST_TOLERANCE)
                    and metric["price"] > level):
                return True
        self.counts["entries_blocked_waiting_for_retest"] += 1
        return False

    def allow_signal_exit(self, symbol, reason, held_seconds):
        if self.confirm_bars > 1:
            _, observed, count = self.exits.get(symbol, (None, None, 0))
            if observed != reason or count < self.confirm_bars:
                self.counts["signal_exits_blocked_by_confirmation"] += 1
                return False
        if held_seconds < self.min_soft_hold_seconds:
            self.counts["signal_exits_blocked_by_min_hold"] += 1
            return False
        return True

    def metrics(self):
        return dict(self.counts)
