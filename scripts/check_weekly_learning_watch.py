"""无物理 Tk 与训练依赖的 LearningWindow 持续监听控制流确定性校验。"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from scripts import weekly_learning_ui as ui

DEADLINE = 5.0
OK = {"new": 1, "matured": 0, "failed_books": 0, "next_label": "2026-10-08"}


class _Stub:
    def __init__(self, value=None):
        self.value, self.kw, self.afters = value, {}, []

    def config(self, **kw): self.kw.update(kw)
    def get(self): return self.value
    def after(self, ms, fn): self.afters.append((ms, fn)); return len(self.afters)
    insert = see = destroy = lambda *_: None


def _window():
    w = ui.LearningWindow.__new__(ui.LearningWindow)
    w.busy = w.closing = w.watching = False
    w.stop, w.events, w.last_seen, w.retry_at, w.worker = Event(), Queue(), None, 0.0, None
    w.root, w.device = _Stub(), _Stub(next(iter(ui.DEVICES)))
    for name in ("train_button", "watch_button", "audit_button", "pin_button",
                 "follow_button", "stop_button", "status", "logs"):
        setattr(w, name, _Stub())
    return w


def _settle(w, drain=True):
    assert w.worker is not None
    w.worker.join(timeout=DEADLINE)
    assert not w.worker.is_alive(), "worker thread exceeded bounded join deadline"
    if drain:
        w.drain()


@contextmanager
def _env(inbox, fake_update, unblock=None, **patches):
    w = _window()
    with ExitStack() as stack:
        for attr, target in (("INBOX", inbox), ("run_update", fake_update), *patches.items()):
            stack.enter_context(patch.object(ui, attr, target))
        stack.enter_context(patch.object(ui.LearningWindow, "reload", return_value=True))
        try:
            yield w
        finally:
            w.stop.set()
            if unblock is not None:
                unblock.set()
            if w.worker is not None and w.worker.is_alive():
                _settle(w, drain=False)


def _test_watch_and_late_arrival(inbox):
    """开启持续训练触发首轮运行；快照后到达的文件在首个空闲轮询触发且不重复。"""
    entered, release, calls = Event(), Event(), []
    def fake_update(device, _send, _stop):
        calls.append((device, ui.signature()))
        if len(calls) == 1:
            entered.set()
            assert release.wait(timeout=DEADLINE)
        return OK
    with _env(inbox, fake_update, unblock=release) as w:
        w.toggle_watch()
        assert w.watching and w.busy and w.watch_button.kw.get("text") == "关闭持续训练"
        assert entered.wait(timeout=DEADLINE)
        (inbox / "a.zip").write_bytes(b"1"); w.watch()
        assert len(calls) == 1 and w.root.afters[-1] == (15000, w.watch)
        release.set(); _settle(w)
        assert not w.busy and w.last_seen == () and w.root.afters[-1] == (120, w.drain)
        w.watch(); assert w.busy
        _settle(w)
        assert not w.busy and len(calls) == 2 and calls[1][1] == ui.signature() == w.last_seen
        w.watch(); assert not w.busy and len(calls) == 2


def _test_between_compare_and_start(inbox):
    """watch 初次比较 signature() 与 start() 记录 last_seen 之间到达的数据会被本轮观察。"""
    orig_sig, sig_calls, seen = ui.signature, 0, []
    (inbox / "b.zip").write_bytes(b"2")
    def racing_sig():
        nonlocal sig_calls
        sig_calls += 1
        snap = orig_sig()
        if sig_calls == 1:
            (inbox / "c.zip").write_bytes(b"3")
        return snap
    with _env(inbox, lambda _d, _s, _st: seen.append(orig_sig()) or OK, signature=racing_sig) as w:
        w.watching, w.last_seen = True, ()
        w.watch()
        assert w.busy and sig_calls == 2
        _settle(w)
        assert [item[0] for item in seen[0]] == ["b.zip", "c.zip"] and w.last_seen == orig_sig()
        w.watch(); assert not w.busy and len(seen) == 1


def _test_device_busy_retry(inbox):
    """DeviceBusy 通过单调时钟延迟重试，不会在到期前空转轮询。"""
    now, calls = [1000.0], 0
    def fake_update(_device, _send, _stop):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ui.DeviceBusy("gpu busy")
        return OK
    with _env(inbox, fake_update, monotonic=lambda: now[0]) as w:
        w.toggle_watch(); _settle(w)
        assert not w.busy and w.watching and calls == 1 and w.retry_at == 1060.0 and w.status.kw.get("fg") == ui.GOLD
        now[0] = 1059.9; w.watch(); assert not w.busy and calls == 1
        now[0] = 1060.0; w.watch(); assert w.busy and w.retry_at == 0.0
        _settle(w)
        assert not w.busy and calls == 2 and w.retry_at == 0.0 and w.status.kw.get("fg") == ui.MINT
        now[0] = 1200.0; w.watch(); assert not w.busy and calls == 2


def _test_cancel(inbox):
    """cancel 会关闭持续监听并置位 stop 事件，且不再响应后续文件到达。"""
    entered, stop_seen = Event(), []
    def fake_update(_device, _send, stop):
        entered.set(); stop_seen.append(stop.wait(timeout=DEADLINE)); return OK
    with _env(inbox, fake_update) as w:
        w.toggle_watch()
        assert w.watching and w.busy and not w.stop.is_set() and entered.wait(timeout=DEADLINE)
        w.cancel()
        assert not w.watching and w.stop.is_set() and w.watch_button.kw.get("text") == "开启持续训练"
        _settle(w)
        assert not w.busy and stop_seen == [True] and "已停止" in w.status.kw.get("text", "")
        (inbox / "d.zip").write_bytes(b"4"); w.watch()
        assert not w.busy and len(stop_seen) == 1


def check():
    """在临时 INBOX 目录中依次执行全部监听控制流校验。"""
    with TemporaryDirectory() as tmp:
        for idx, fn in enumerate((_test_watch_and_late_arrival, _test_between_compare_and_start,
                                   _test_device_busy_retry, _test_cancel)):
            inbox = Path(tmp) / f"inbox_{idx}"; inbox.mkdir(); fn(inbox)
    print("WATCH PASS: activation, late arrival, pre-start race, DeviceBusy retry, cancellation")


if __name__ == "__main__":
    check()
