"""Historical catch-up changes pacing only; never eligibility or persistence."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from terminal.runtime import Runtime
from terminal.config import Session

@pytest.mark.parametrize('mode', ['due','future','paused','ai','normal_speed','public','remote'])
def test_catchup_is_only_for_due_historical_rule_paper(tmp_path,mode):
    rt=Runtime(tmp_path)
    try:
        s=rt.new(Session(consent=True,speed=3600))
        s.update(lifecycle_status='RUNNING',next_scan=s['start'])
        if mode=='future':s['next_scan']=s['start']+60
        if mode=='paused':s['lifecycle_status']='PAUSED'
        if mode=='ai':s['engine_override']='ai'
        if mode=='normal_speed':s['config']['speed']=1
        if mode=='public':s['config']['source']='public'
        if mode=='remote':s['config']['execution']='live'
        with rt.db.db:rt.db.save(s)
        with patch('terminal.runtime.market_time',return_value=s['start']):
            assert rt.replay_delay(.04)==(.001 if mode=='due' else .04)
        assert rt.db.load()==s
        assert rt.db.db.execute('PRAGMA synchronous').fetchone()[0]==2
    finally:rt.shutdown();rt.db.db.close()


class FakeStop:
    def __init__(self, ticks, batches):
        self.ticks = ticks
        self.batches = batches
        self.waits = []
        self.stopped = False

    def wait(self, delay):
        self.waits.append((delay, len(self.ticks)))
        return self.is_set() or len(self.waits) > self.batches

    def is_set(self):
        return self.stopped


def run_loop(monkeypatch, *, tick_time=0., delays=None, stop_after=None, batches=1, lane="market"):
    ticks = []
    clock = SimpleNamespace(now=0.)
    stop = FakeStop(ticks, batches)
    runtime = SimpleNamespace(
        exit=stop,
        replay_delay=Mock(return_value=.001, side_effect=delays),
        acceptance_trace=Mock(),
    )

    def step():
        ticks.append(clock.now)
        clock.now += tick_time
        if len(ticks) == stop_after:
            stop.stopped = True

    monkeypatch.setenv("SMART_MONEY_ACCEPTANCE_TRACE", "1")
    with patch("terminal.runtime.time.monotonic", side_effect=lambda: clock.now):
        Runtime.loop(runtime, lane, step, .04)
    return stop.waits, runtime


def test_due_replay_yields_after_eight_ticks_and_traces_each_tick(monkeypatch):
    waits, runtime = run_loop(monkeypatch, batches=2)
    assert waits == [(.04, 0), (.001, 8), (.001, 16)]
    assert runtime.replay_delay.call_count == 16
    assert runtime.acceptance_trace.call_count == 16


@pytest.mark.parametrize(("tick_time", "count"), [(.025, 2), (.06, 1)])
def test_due_replay_checks_budget_before_starting_another_tick(monkeypatch, tick_time, count):
    waits, runtime = run_loop(monkeypatch, tick_time=tick_time)
    assert waits == [(.04, 0), (.001, count)]
    assert runtime.replay_delay.call_count == count


def test_due_replay_stops_after_exit_is_set(monkeypatch):
    waits, runtime = run_loop(monkeypatch, stop_after=1)
    assert waits == [(.04, 0), (.001, 1)]
    assert runtime.replay_delay.call_count == 1


def test_due_replay_yields_when_next_tick_is_ineligible(monkeypatch):
    waits, runtime = run_loop(monkeypatch, delays=[.001, .04])
    assert waits == [(.04, 0), (.04, 2)]
    assert runtime.replay_delay.call_count == 2


def test_ineligible_market_steps_once(monkeypatch):
    waits, runtime = run_loop(monkeypatch, delays=[.04])
    assert waits == [(.04, 0), (.04, 1)]
    runtime.replay_delay.assert_called_once_with(.04)


def test_nonmarket_steps_once_without_replay_delay_or_trace(monkeypatch):
    waits, runtime = run_loop(monkeypatch, lane="hosted")
    assert waits == [(.04, 0), (.04, 1)]
    runtime.replay_delay.assert_not_called()
    runtime.acceptance_trace.assert_not_called()
