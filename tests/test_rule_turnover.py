import pytest

from challenge import manager
from events.store import Store
from execution.broker import fill
from execution.paper_queue import queue
from market.feeds import START, historical
from strategy import ensemble
from strategy.rules import analyze
from strategy.turnover import TurnoverPolicy, higher_timeframe_aligned, round_trip_break_even
from terminal.config import Session


def test_cost_hurdle_matches_buy_and_sell_cash_flows():
    slip, fee_pct = 0.002, 0.1
    hurdle = round_trip_break_even(slip, fee_pct)
    buy = 100 * (1 + slip) * (1 + fee_pct / 100)
    sale = 100 * (1 + hurdle) * (1 - slip) * (1 - fee_pct / 100)
    assert sale == pytest.approx(buy)
    policy = TurnoverPolicy(cost_multiple=1.5)
    quote = {"slip": slip, "momentum": hurdle * 1.5}
    assert not policy.allow_entry(quote, {"fee": fee_pct})
    quote["momentum"] += 0.000001
    assert policy.allow_entry(quote, {"fee": fee_pct})
    assert policy.metrics() == {"entry_checks": 2, "entries_blocked_by_cost": 1}


def test_confirmation_counts_distinct_consecutive_closed_minutes():
    policy = TurnoverPolicy(confirm_bars=2)
    quote = {"symbol": "BTC", "time": START, "buy": True, "trend": 0, "momentum": 0.01}
    policy.observe([quote], {})
    policy.observe([quote], {})
    assert not policy.allow_entry(quote, {})
    quote["time"] += 120
    policy.observe([quote], {})
    assert not policy.allow_entry(quote, {})
    quote["time"] += 60
    policy.observe([quote], {})
    assert policy.allow_entry(quote, {})
    quote["buy"] = False
    policy.observe([quote], {})
    quote["buy"] = True
    quote["time"] += 60
    policy.observe([quote], {})
    assert not policy.allow_entry(quote, {})


@pytest.mark.parametrize(("flag", "change", "blocked_counter"), [
    ("trend_filter", {"trend": 0.0}, "entries_blocked_by_trend"),
    ("trend_filter", {"ema9": 100.0}, "entries_blocked_by_trend"),
    ("breakout_filter", {"breakout": 0.0}, "entries_blocked_by_breakout"),
    ("breakout_filter", {"relative": 1.249}, "entries_blocked_by_breakout"),
])
def test_entry_quality_filter_rejects_weak_signal_and_accepts_confirmed_signal(
    flag, change, blocked_counter
):
    policy = TurnoverPolicy(**{flag: True})
    qualified = {"trend": .002, "ema9": 101., "ema21": 100.,
                 "breakout": .001, "relative": 1.25}
    assert not policy.allow_entry({**qualified, **change}, {})
    assert policy.allow_entry(qualified, {})
    assert policy.metrics() == {"entry_checks": 2, blocked_counter: 1}
    assert TurnoverPolicy().allow_entry({}, {})


@pytest.fixture
def session(tmp_path, monkeypatch):
    db = Store(tmp_path / "replay.sqlite")
    settings = Session(consent=True, product="spot", execution="paper",
                       source="history", capital=1000).settings()
    with db.db:
        state = manager.create(db, {}, validated=settings)
    bars = historical(START)["BTC"]
    quote = dict(analyze(bars, START, settings), price=100., slip=.001,
                 buy=True, valid=True, momentum=.01, trend=0.)
    monkeypatch.setattr(manager, "analyze", lambda rows, t, config: dict(quote, time=t))
    monkeypatch.setattr(ensemble, "enrich", lambda rows, metric, config: metric)
    try:
        yield db, state, quote, {"BTC": bars}
    finally:
        db.db.close()


def test_confirmed_entry_still_fills_only_on_the_next_bar(session):
    db, state, _, rows = session
    policy = TurnoverPolicy(cost_multiple=1.5, confirm_bars=2)
    with db.db:
        manager.scan(db, state, START, rows, rule_policy=policy)
        assert not state.get("paper_pending")
        manager.scan(db, state, START + 60, rows, rule_policy=policy)
        assert state["paper_pending"]["BTC"]["side"] == "BUY"
        assert not db.entries("fills", state["id"])
        manager.scan(db, state, START + 120, rows, rule_policy=policy)
        trade, = db.entries("fills", state["id"])
        assert trade["kind"] == "BUY"
        assert trade["t"] == START + 120


def test_quality_filters_only_gate_new_entry_then_use_existing_paper_queue(session):
    db, state, quote, rows = session
    policy = TurnoverPolicy(cost_multiple=1.5, confirm_bars=2,
                            trend_filter=True, breakout_filter=True)
    quote.update(ema9=101., ema21=100., breakout=.001, relative=1.24)
    with db.db:
        manager.scan(db, state, START, rows, rule_policy=policy)
        manager.scan(db, state, START + 60, rows, rule_policy=policy)
        assert not state.get("paper_pending")
        quote["trend"] = .002
        manager.scan(db, state, START + 120, rows, rule_policy=policy)
        assert not state.get("paper_pending")
        quote["relative"] = 1.25
        manager.scan(db, state, START + 180, rows, rule_policy=policy)
        assert state["paper_pending"]["BTC"]["side"] == "BUY"
        assert not db.entries("fills", state["id"])
        manager.scan(db, state, START + 240, rows, rule_policy=policy)
        trade, = db.entries("fills", state["id"])
        assert (trade["kind"], trade["t"]) == ("BUY", START + 240)
    counts = policy.metrics()
    assert counts["entries_blocked_by_trend"] == 1
    assert counts["entries_blocked_by_breakout"] == 1


def test_higher_timeframe_changes_only_when_next_fifteen_minute_bar_closes():
    closed = [(START + step * 900, 100, 115, 80, 100 + step, 10_000)
              for step in range(12)]
    last_close = closed[-1][0]
    unfinished = (last_close + 60, 100, 115, 80, 80, 10_000)
    next_close = (last_close + 900, 100, 115, 80, 80, 10_000)
    candles = [*closed, unfinished, next_close]
    assert higher_timeframe_aligned(candles, last_close + 840)
    assert not higher_timeframe_aligned(candles, last_close + 900)
    assert not higher_timeframe_aligned(closed[1:], last_close)


def retest_candles(timestamp, price, low):
    history = [(timestamp - offset * 60, 99.9, 100., 99.8, 99.9, 10_000)
               for offset in range(20, 0, -1)]
    return [*history, (timestamp, price, max(price, 100.), low, price, 20_000)]


def test_retest_has_a_minimum_delay_and_one_entry_signal_per_setup():
    policy = TurnoverPolicy(breakout_filter=True, retest_filter=True)
    quote = {"symbol": "BTC", "time": START, "price": 100.4, "breakout": .004, "relative": 1.25}
    assert not policy.allow_entry(quote, {}, candles=retest_candles(START, 100.4, 100.3))
    quote.update(time=START + 60, price=100.1, breakout=-.001, relative=.9)
    assert not policy.allow_entry(quote, {}, candles=retest_candles(quote["time"], 100.1, 100.))
    quote["time"] += 60
    assert not policy.allow_entry(quote, {}, candles=retest_candles(quote["time"], 100.3, 100.25))
    quote["time"] += 60
    assert policy.allow_entry(quote, {}, candles=retest_candles(quote["time"], 100.1, 100.))
    assert not policy.allow_entry(quote, {}, candles=retest_candles(quote["time"], 100.1, 100.))
    assert policy.metrics()["retest_signals_confirmed"] == 1


@pytest.mark.parametrize(("minutes", "price"), [(3, 99.79), (13, 100.1)])
def test_retest_disarms_after_a_failed_close_or_timeout(minutes, price):
    policy = TurnoverPolicy(breakout_filter=True, retest_filter=True)
    quote = {"symbol": "BTC", "time": START, "price": 100.4, "breakout": .004, "relative": 1.25}
    assert not policy.allow_entry(quote, {}, candles=retest_candles(START, 100.4, 100.3))
    quote.update(time=START + minutes * 60, price=price, breakout=-.001, relative=.9)
    policy.observe([quote], {})
    quote.update(time=quote["time"] + 60, price=100.1)
    assert not policy.allow_entry(quote, {}, candles=retest_candles(quote["time"], 100.1, 100.))


def test_retest_queues_on_confirmed_closed_bar_and_fills_on_next_bar(session):
    db, state, quote, _ = session
    policy = TurnoverPolicy(confirm_bars=2, breakout_filter=True, retest_filter=True)
    quote.update(price=100.4, breakout=.004, relative=1.25)
    with db.db:
        for minute in (0, 1, 2):
            t = START + minute * 60
            manager.scan(db, state, t, {"BTC": retest_candles(t, 100.4, 100.3)}, rule_policy=policy)
            assert not state.get("paper_pending")
        quote.update(price=100.1, breakout=-.001, relative=.9)
        manager.scan(db, state, START + 180,
                     {"BTC": retest_candles(START + 180, 100.1, 100.)}, rule_policy=policy)
        assert state["paper_pending"]["BTC"]["side"] == "BUY"
        assert not db.entries("fills", state["id"])
        manager.scan(db, state, START + 240,
                     {"BTC": retest_candles(START + 240, 100.1, 100.)}, rule_policy=policy)
        trade, = db.entries("fills", state["id"])
        assert (trade["kind"], trade["t"]) == ("BUY", START + 240)


def test_two_equal_soft_exit_signals_required(session):
    db, state, quote, rows = session
    policy = TurnoverPolicy(confirm_bars=2)
    with db.db:
        fill(db, state, "BTC", "BUY", quote, 100., "测试入场")
        quote.update(trend=-.01, momentum=-.01)
        manager.scan(db, state, START, rows, rule_policy=policy)
        assert not state.get("paper_pending")
        quote["trend"] = 0.
        manager.scan(db, state, START + 60, rows, rule_policy=policy)
        assert not state.get("paper_pending")
        manager.scan(db, state, START + 120, rows, rule_policy=policy)
        assert state["paper_pending"]["BTC"]["reason"] == "动量衰减"


def test_soft_exit_wait_uses_completed_entry_and_still_needs_confirmation(session):
    db, state, quote, rows = session
    policy = TurnoverPolicy(confirm_bars=2, min_soft_hold_minutes=15)
    with db.db:
        fill(db, state, "BTC", "BUY", quote, 100., "测试入场")
        quote.update(trend=-.01, momentum=-.01)
        for minutes in (0, 1, 13, 14):
            manager.scan(db, state, START + minutes * 60, rows, rule_policy=policy)
            assert not state.get("paper_pending")
        manager.scan(db, state, START + 15 * 60, rows, rule_policy=policy)
        assert state["paper_pending"]["BTC"]["reason"] == "趋势反转"
        assert not db.entries("fills", state["id"], kind="SELL")
        manager.scan(db, state, START + 16 * 60, rows, rule_policy=policy)
        trade, = db.entries("fills", state["id"], kind="SELL")
        assert trade["t"] == START + 16 * 60
    assert policy.metrics()["signal_exits_blocked_by_min_hold"] == 2


def test_same_symbol_cooldown_starts_at_sell_fill_and_leaves_other_symbols_eligible(session):
    db, state, quote, rows = session
    policy = TurnoverPolicy(same_symbol_cooldown_minutes=15)
    with db.db:
        state["t"] = START - 180
        fill(db, state, "BTC", "BUY", quote, 100., "测试入场")
        state["t"] = START
        queue(db, state, "BTC", "SELL", quote, 0, "动量衰减")
        manager.scan(db, state, START, rows, rule_policy=policy)
        assert policy.allow_entry({"symbol": "BTC", "time": START}, {})
        manager.scan(db, state, START + 60, rows, rule_policy=policy)
        sell, = db.entries("fills", state["id"], kind="SELL")
        assert sell["t"] == START + 60
        assert not state["paper_pending"]
        assert policy.allow_entry({"symbol": "ETH", "time": START + 60}, {})
        manager.scan(db, state, START + 15 * 60, rows, rule_policy=policy)
        assert not state["paper_pending"]
        manager.scan(db, state, START + 16 * 60, rows, rule_policy=policy)
        assert state["paper_pending"]["BTC"]["side"] == "BUY"
    assert policy.metrics()["entries_blocked_by_reentry_cooldown"] == 2


@pytest.mark.parametrize(("price", "high", "held", "why"), [
    (96., 100., 0, "固定止损"),
    (100., 105., 0, "移动止损"),
    (105., 100., 0, "策略止盈"),
    (100., 100., 3600, "时间止损"),
])
def test_protection_and_time_exit_run_on_the_first_bar(session, price, high, held, why):
    db, state, quote, rows = session
    with db.db:
        fill(db, state, "BTC", "BUY", quote, 100., "测试入场")
        state["positions"]["BTC"].update(high=high, opened=START - held)
        quote.update(price=price, momentum=-.01)
        policy = TurnoverPolicy(
            confirm_bars=2, trend_filter=True, breakout_filter=True,
            min_soft_hold_minutes=15, same_symbol_cooldown_minutes=15,
            higher_timeframe_filter=True, retest_filter=True,
        )
        manager.scan(db, state, START, rows, rule_policy=policy)
        order = state["paper_pending"]["BTC"]
        assert (order["side"], order["reason"]) == ("SELL", why)


@pytest.mark.parametrize(("field", "value"), [
    ("execution", "live"), ("source", "public"), ("engine", "ai"),
])
def test_policy_is_rejected_outside_historical_paper_rules(session, field, value):
    db, state, _, rows = session
    state["config"][field] = value
    with pytest.raises(ValueError, match="历史纸面规则"):
        manager.scan(db, state, START, rows, rule_policy=TurnoverPolicy())
