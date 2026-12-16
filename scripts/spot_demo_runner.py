"""One desktop research session. No account auto-discovery or unattended Demo re-arm."""

import json
import os
import subprocess
import time
from collections import deque
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, RLock, Thread

from scripts import spot_train_scratch
from scripts.spot_demo_ledger import LOCAL, DemoError, Ledger, fresh, paper, require
from scripts.spot_demo_market import (
    BASE,
    SYMBOLS,
    FeedError,
    market_loop,
    millis,
    sync,
    utc_day,
)
from scripts.spot_demo_model import load_signal
from scripts.spot_demo_orders import DemoSession
from scripts.spot_demo_tape import Tape
from scripts.spot_demo_time import EXCHANGE_TIME
from scripts.spot_demo_wire import (
    DemoReadInterrupted,
    DemoSlowClockRead,
    DemoTransitDelay,
    DemoTransport,
)
from scripts.weekly_learning_store import encode, exclusive

PROJECT = Path(__file__).resolve().parents[1]
GPU = PROJECT / "artifacts/dec12-weekly-gpu"
NO_ACCOUNT = {
    "connected": False,
    "ready": False,
    "tested": False,
    "free": None,
    "open": None,
    "unresolved": 0,
}
VENUE_CAUSES = frozenset(
    {
        "venue_cooldown",
        "venue_redirect",
        "venue_response",
        "venue_auth",
        "venue_timestamp",
        "venue_transport",
        "venue_clock",
    }
)
STOP_CAUSES = VENUE_CAUSES | frozenset(
    {
        "manual",
        "shutdown",
        "clock_jump",
        "clock_check",
        "market",
        "service",
        "renderer",
        "account_io",
        "slow_time_read",
        "account_check",
        "order_check",
        "other",
    }
)


def child_environment(folder):
    # The trainer sees the per-run scratch volume only, never the account's environment.
    return spot_train_scratch.environment(folder)


def refresh_model(day, public_info, cancel):
    """A separate, socket-blocked trainer receives only closed files in its own chain."""
    exe = GPU / "env/Scripts/python.exe"
    if not exe.is_file():
        raise DemoError("缺少本项目 GPU 训练环境，周模型暂停。短周期观察仍可运行")
    # Pin tempfile before importing torch. A full volume must never redirect a job
    # to the OS disk. Keep stdout reserved for the trainer's single JSON response.
    bootstrap = (
        "import contextlib,runpy,sys\n"
        "from scripts.spot_train_scratch import _worker\n"
        "with contextlib.redirect_stdout(sys.stderr): _worker(False)\n"
        "runpy.run_module('scripts.spot_demo_model',run_name='__main__')"
    )
    args = [str(exe), "-X", "utf8", "-B", "-s", "-c", bootstrap]
    with spot_train_scratch.scratch() as folder, subprocess.Popen(
        args,
        cwd=PROJECT,
        env=child_environment(folder),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        deadline = time.monotonic() + 900
        try:
            while True:
                try:
                    output, _ = proc.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if cancel.is_set() or time.monotonic() >= deadline:
                        raise InterruptedError from None
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=12)
    require(proc.returncode == 0, "训练或校验失败，请核对研究基线、显存与收盘数据")
    result = json.loads(output)
    signal, key = load_signal(day)
    require(
        str(day) == result["day"] == public_info["end"]
        and result["key"] == key
        and signal["source"] == public_info["sha"]
        and day == utc_day(millis()),
        "预测与已核验行情不匹配",
    )
    return signal, key, result


def recent(ledger, who):
    rows = []
    for row in reversed(ledger.rows(who)[-24:]):
        fill = json.loads(row["evidence"]) if row["evidence"] else {}
        rows.append(
            {
                "ts": row["ts"],
                "sym": row["sym"],
                "side": row["side"],
                "status": row["status"],
                "amount": fill.get("quote"),
                "qty": fill.get("qty"),
                "fees": fill.get("fees"),
                "px": row["px"],
                "slip": fill.get("slippage"),
                "ref": fill.get("ref"),
            }
        )
    return rows


class Controller:
    def __init__(self, root=BASE):
        self.root = Path(root)
        self.stop, self.armed, self.wake = Event(), Event(), Event()
        self.guard = RLock()
        self.messages = deque(maxlen=48)
        self.requests = Queue(maxsize=1)
        self.threads = []
        self.started = False
        self.epoch = 0
        self.last_demo_step = None
        self.last_halt = None
        self.execution_halt = None
        self.sync_retries = 0
        self.last_clock_probe = None
        self.time_epoch = 0
        self.last_clock = None
        self.signal = None
        self.key = None
        self.state = {
            "feed": "等待币安公开行情",
            "ticks": 0,
            "quotes": {},
            "sources": {},
            "learning": "正在核验历史与收盘价",
            "learned": {},
            "weekly": {},
            "local": {},
            "local_note": {},
            "tape": {},
            "tape_note": "正在等待报价",
            "account": dict(NO_ACCOUNT),
            "checked_at": None,
            "book": {},
            "demo_note": "未连接，仅本地模拟",
            "trades": {},
            "busy": False,
        }

    def notice(self, field, text):
        with self.guard:
            if self.state.get(field) != text:
                self.state[field] = text
                self.messages.appendleft((millis(), text))

    def snapshot(self):
        with self.guard:
            return {
                **deepcopy(self.state),
                "messages": list(self.messages),
                "armed": self.armed.is_set(),
                "demo_service": self._execution_health(millis()),
            }

    def quotes(self):
        with self.guard:
            return self.state["quotes"].copy()

    def accept(self, q, source):
        s = q["symbol"]
        if s not in SYMBOLS or source not in ("WebSocket", "REST"):
            return
        with self.guard:
            if self.stop.is_set() or self.state["quotes"].get(s, {}).get("ts", 0) > q["ts"]:
                return
            self.state["quotes"][s] = q.copy()
            self.state["sources"][s] = source
            self.state["ticks"] += 1
            self.state["feed"] = source

    def today(self, now):
        with self.guard:
            if self.signal and self.signal["decision"] == str(utc_day(now)):
                return self.signal, self.key
            return None, None

    def _learn(self):
        while not self.stop.is_set():
            day = utc_day(millis())
            if self.today(millis())[0]:
                self.wake.wait(10)
                self.wake.clear()
                continue
            with self.guard:
                epoch = self.time_epoch
                self.state.update(weekly={}, learned={})
            delay = 60
            try:
                self.notice("learning", "检查币安已收盘日线…")
                data = sync(stopped=self.stop.is_set)
                if self.stop.is_set():
                    return
                if data["end"] != str(day) or utc_day(millis()) != day:
                    self.notice("learning", "等待币安确认 UTC 换日，暂不启用新信号")
                    self.stop.wait(10)
                    continue
                self.notice("learning", "核验 195 周基准，更新独立模型…")
                signal, key, meta = refresh_model(day, data, self.stop)
                with self.guard:
                    if epoch != self.time_epoch:
                        continue
                    self.signal, self.key = signal, key
                    self.state.update(weekly=signal, learned=meta)
                self.notice("learning", "今日预测已核验")
                continue
            except FeedError as exc:
                self.notice("learning", str(exc))
                delay = max(60, exc.wait)
            except DemoError as exc:
                self.notice("learning", str(exc))
            except Exception:  # noqa: BLE001 - keep the worker alive with no unverified signal
                self.notice("learning", "日线或模型核验未完成，已暂停周模型开仓")
            self.stop.wait(delay)

    def halt(self, reason="官方模拟已暂停，已发出的委托仍需核对", *, cause="other"):
        with self.guard:
            self.last_halt = cause if isinstance(cause, str) and cause in STOP_CAUSES else "other"
            if self.armed.is_set():
                # Later public outages must not erase why execution first stopped.
                self.execution_halt = self.last_halt
            self.armed.clear()
            self.epoch += 1
            self.notice("demo_note", reason)

    def _clock(self, now, mono):
        with self.guard:
            prior = self.last_clock
            self.last_clock = now, mono
            if prior and (
                now - prior[0] > 15000
                or now < prior[0]
                or mono < prior[1]
                or abs(now - prior[0] - 1000 * (mono - prior[1])) > 2000
            ):
                self.halt("检测到休眠或时钟跳变，已停止官方模拟，请重新核对", cause="clock_jump")
                self.time_epoch += 1
                self.state["quotes"].clear()
                self.state["sources"].clear()
                self.state.update(weekly={}, learned={}, feed="等待重新同步")
                self.signal, self.key = None, None
                self.wake.set()
                return False
        return True

    def active(self):
        with self.guard:
            anchor = self.last_clock
            return bool(
                anchor
                and not self.stop.is_set()
                and self.armed.is_set()
                and EXCHANGE_TIME.ready()
                and 0 <= millis() - anchor[0] <= 5000
                and 0 <= time.monotonic() - anchor[1] <= 5
            )

    def _execution_health(self, now):
        """Caller holds guard. Project only liveness, never balances, identifiers or error text."""
        checked = self.state["checked_at"]
        stepped = self.last_demo_step
        if self.stop.is_set():
            phase = "closed"
        elif self.state.get("fault"):
            phase = "fault"
        elif self.armed.is_set():
            if not self.active() or checked is None or not -2000 <= now - checked <= 90_000:
                phase = "unconfirmed"
            elif stepped is None:
                phase = "starting" if now - checked < 30_000 else "unconfirmed"
            else:
                phase = "running" if -2000 <= now - stepped <= 30_000 else "unconfirmed"
        elif self.state["busy"]:
            phase = "checking"
        elif self.last_halt:
            phase = "paused"
        else:
            phase = "idle"
        return {
            "phase": phase,
            "last_check": checked,
            "last_step": stepped,
            "last_halt": self.last_halt,
            "execution_halt": self.execution_halt,
            "read_retries": self.sync_retries,
            "last_clock_probe": self.last_clock_probe,
        }

    def _status(self, now):
        with self.guard:
            # Only anonymous health and local counts. Keep public and execution liveness separate.
            data = {
                "ts": now,
                "pid": os.getpid(),
                "demo_service": self._execution_health(now),
                "source": self.state["feed"],
                "updates": self.state["ticks"],
                "seen": len(self.state["quotes"]),
                "day": self.state["weekly"].get("decision"),
                "learning": self.state["learning"],
                "tape": self.state["tape"].get("totals", {}),
                "local_orders": {k: v.get("count") for k, v in self.state["local"].items()},
                "running": not self.stop.is_set(),
            }
        name = self.root / "status.json"
        tmp = self.root / ("status." + str(os.getpid()) + ".tmp")
        require(not tmp.is_symlink() and not name.is_symlink(), "状态文件地址异常")
        tmp.write_bytes(encode(data))
        os.replace(tmp, name)

    def _local(self):
        with closing(Ledger(self.root)) as ledger, closing(Tape(self.root)) as tape:
            from scripts.spot_desk_metrics import PaperMarks

            marks = {who: PaperMarks(who) for who in LOCAL}
            next_book, next_write = 0.0, 0.0
            while not self.stop.is_set():
                now, mono = millis(), time.monotonic()
                if not self._clock(now, mono):
                    self.stop.wait(0.5)
                    continue
                with self.guard:
                    quotes, sources = self.quotes(), self.state["sources"].copy()
                try:
                    tape.update(quotes, sources, now)
                    live = tape.snapshot()
                    with self.guard:
                        self.state.update(
                            tape=live,
                            tape_note="等待未来报价"
                            if not live["totals"].get("scored")
                            else "后续报价已用于学习",
                        )
                except DemoError as exc:
                    self.notice("tape_note", str(exc))
                if mono >= next_book:
                    signal, key = self.today(now)
                    for who in LOCAL:
                        reason = ""
                        try:
                            book = paper(ledger, who, signal, key, quotes, now)
                        except DemoError as exc:
                            reason = str(exc)
                            book = ledger.summary(who, quotes, now)
                        trades = recent(ledger, who)
                        book.update(marks[who].update(ledger.db, now, book.get("nav")))
                        with self.guard:
                            self.state["local"][who] = book
                            self.state["local_note"][who] = reason
                            self.state["trades"][who] = trades
                    next_book = mono + 2
                if mono >= next_write:
                    try:
                        self._status(now)
                    except OSError:
                        self.notice("tape_note", "无法更新运行状态文件")
                    next_write = mono + 10
                if self.armed.is_set() and not any(0 <= now - q["ts"] <= 12000 for q in quotes.values()):
                    self.halt("行情中断，官方模拟已暂停。请重新核对后启动", cause="market")
                self.stop.wait(0.55)

    def request(self, name, pair=None):
        """The GUI is the sole source of ephemeral credentials and explicit arming requests."""
        if name == "pause":
            self.halt(cause="manual")
            return True
        with self.guard:
            if (
                self.stop.is_set()
                or self.state["busy"]
                or name not in ("connect", "sync", "test", "arm", "disconnect")
            ):
                return False
            account = self.state["account"]
            if name == "connect":
                if account["connected"] or not pair or len(pair) != 2:
                    return False
            elif not account["connected"] or pair is not None:
                return False
            if name == "arm" and (
                not account["ready"] or not account["tested"] or account["unresolved"]
            ):
                return False
            self.armed.clear()
            self.epoch += 1
            try:
                self.requests.put_nowait((name, pair, self.epoch))
            except Full:
                return False
            self.state["busy"] = True
            self.notice("demo_note", "正在与币安 Demo 核对…")
            return True

    def _render_account(self, session, ledger):
        account, book, trades = dict(NO_ACCOUNT), {}, []
        if session is not None:
            account = session.status()
            if session.who:
                book = ledger.summary(session.who, self.quotes(), millis())
                trades = recent(ledger, session.who)
        else:
            account["unresolved"] = len(ledger.uncertain())
        with self.guard:
            self.state.update(account=account, book=book)
            self.state["trades"]["demo"] = trades

    def _record_clock_probe(self, exc):
        probe = getattr(exc, "clock_probe", None)
        if not isinstance(probe, dict) or probe.get("reason") not in (
            "malformed", "wall_jump", "slow_fresh", "slow_transit", "outside_window", "server_skew"
        ):
            return
        fields = ("at", "rtt_ms", "wall_delta_ms", "age_ms", "offset_ms")
        with self.guard:
            self.last_clock_probe = {"reason": probe["reason"]}
            for k in fields:
                if type(probe.get(k)) is int:
                    self.last_clock_probe[k] = probe[k]

    def _periodic_sync(self, session, epoch, *, operator=False):
        """A single read-only retry outside any ledger transaction, never a retry of step/order."""

        def cancelled():
            return self.stop.is_set() or self.epoch != epoch

        if cancelled():
            return False
        try:
            session.sync()
        except (DemoReadInterrupted, DemoTransitDelay) as exc:
            self._record_clock_probe(exc)
            in_transit = isinstance(exc, DemoTransitDelay)

            def safe_to_read():
                if operator:
                    return (
                        not self.armed.is_set()
                        and EXCHANGE_TIME.snapshot()["verified"] is True
                        and not session.ledger.uncertain()
                    )
                return (
                    self.active()
                    and not session.ledger.uncertain()
                    and (not in_transit or EXCHANGE_TIME.snapshot()["verified"])
                )

            if cancelled():
                return False
            if not safe_to_read():
                raise
            if self.stop.wait(0.5) or cancelled():
                return False
            if not safe_to_read():
                raise
            with self.guard:
                if cancelled():
                    return False
                self.sync_retries += 1
                action = "账户核对" if operator else "定期对账"
                note = action + ("取时延迟，已丢弃旧时间，正在重新取时" if in_transit else "读取中断，正在重新查询")
                self.notice("demo_note", note + "。不会重发委托")
            session.sync()
        return not cancelled()

    def _demo(self):
        with closing(Ledger(self.root)) as ledger:
            session = None
            self._render_account(None, ledger)
            next_sync, next_step = 0.0, 0.0
            try:
                while not self.stop.is_set():
                    name, pair, epoch = "", None, self.epoch
                    checking_account = False
                    try:
                        name, pair, epoch = self.requests.get(timeout=0.45)
                    except Empty:
                        if not self.armed.is_set() or time.monotonic() < next_step:
                            continue
                        name = "step"
                    try:
                        if self.stop.is_set() or epoch != self.epoch:
                            continue
                        if name == "connect":
                            session = DemoSession(DemoTransport(*pair), ledger, self.active)
                            pair = None
                            if not self._periodic_sync(session, epoch, operator=True):
                                session.disconnect()
                                session = None
                                continue
                            with self.guard:
                                self.state["checked_at"] = millis()
                            result = (
                                "模拟账户已核验，请测试委托"
                                if session.ready
                                else "已连接，仅查看。账户不具备现货模拟权限"
                            )
                        elif name == "disconnect":
                            session.disconnect()
                            session = None
                            with self.guard:
                                self.state["checked_at"] = None
                                self.last_halt = None
                                self.execution_halt = None
                                self.last_demo_step = None
                            result = "已断开官方模拟，本地对照继续运行"
                        elif name == "sync":
                            if not self._periodic_sync(session, epoch, operator=True):
                                session.ready = False
                                continue
                            with self.guard:
                                self.state["checked_at"] = millis()
                            result = "模拟余额与挂单已核对，自动执行未开启"
                        elif name == "test":
                            session.test(self.quotes)
                            with self.guard:
                                self.state["checked_at"] = millis()
                            result = "官方测试委托通过，未进入撮合。可启动模拟"
                        elif name == "arm":
                            session.sync()
                            with self.guard:
                                self.state["checked_at"] = millis()
                            require(session.ready and session.tested, "请先核对模拟账户与测试委托")
                            now = millis()
                            require(self.today(now)[0], "当日模型未就绪")
                            fresh(self.quotes().get("BTCUSDT"), "BTCUSDT", now)
                            with self.guard:
                                require(epoch == self.epoch and not self.stop.is_set(), "官方模拟已停止")
                                self.last_demo_step = None
                                self.last_halt = None
                                self.execution_halt = None
                                self.armed.set()
                                require(self.active(), "行情与账本服务未就绪")
                            next_sync, next_step = time.monotonic() + 60, 0.0
                            result = "官方模拟已启动，等待符合条件的信号"
                        else:
                            require(self.active(), "行情或账本线程中断，已暂停官方模拟")
                            checking_account = time.monotonic() >= next_sync
                            if checking_account:
                                if not self._periodic_sync(session, epoch):
                                    continue
                                with self.guard:
                                    self.state["checked_at"] = millis()
                                checking_account = False
                                next_sync = time.monotonic() + 60
                            if epoch != self.epoch or self.stop.is_set():
                                continue
                            signal, key = self.today(millis())
                            session.step(signal, key, self.quotes)
                            with self.guard:
                                if epoch == self.epoch and self.armed.is_set():
                                    self.last_demo_step = millis()
                            next_step = time.monotonic() + 4
                            result = "仅限币安 Demo · 运行中"
                        if epoch == self.epoch:
                            self.notice("demo_note", result)
                    except Exception as exc:  # noqa: BLE001 - any fault must disarm the matching epoch
                        with self.guard:
                            if epoch == self.epoch:
                                self._record_clock_probe(exc)
                                if not EXCHANGE_TIME.ready():
                                    cause = "clock_check"
                                elif name == "step" and not checking_account:
                                    cause = "order_check"
                                elif isinstance(exc, DemoSlowClockRead):
                                    cause = "slow_time_read"
                                elif isinstance(exc, DemoReadInterrupted):
                                    cause = "account_io"
                                elif (
                                    isinstance(exc, DemoError)
                                    and isinstance(exc.category, str)
                                    and exc.category in VENUE_CAUSES
                                ):
                                    cause = exc.category
                                else:
                                    cause = "account_check"
                                self.halt(
                                    str(exc)
                                    if isinstance(exc, DemoError)
                                    else "模拟响应或本地对账异常，已暂停。请重新核对",
                                    cause=cause,
                                )
                        if session is not None:
                            session.ready = False
                            if not session.who:
                                session.disconnect()
                                session = None
                    finally:
                        pair = None
                        self._render_account(session, ledger)
                        if name != "step":
                            self.requests.task_done()
                            with self.guard:
                                self.state["busy"] = False
            finally:
                if session is not None:
                    session.disconnect()
                while not self.requests.empty():
                    self.requests.get_nowait()
                    self.requests.task_done()

    def _serve(self, label, func):
        try:
            func()
        except Exception:  # noqa: BLE001 - final thread boundary must disarm on unexpected errors
            if not self.stop.is_set():
                self.halt(label + "异常退出，官方模拟已暂停", cause="service")
                self.notice("fault", label + "异常退出，请关闭后重启并核验本地文件")

    def _stream(self):
        market_loop(self.stop, self.accept, lambda msg: self.notice("feed", msg))
        if not self.stop.is_set():
            self.halt("币安行情不可用，已停止官方模拟", cause="market")

    def start(self):
        require(not self.started and not self.stop.is_set(), "请勿重复启动")
        self.root.mkdir(parents=True, exist_ok=True)
        require(
            not self.root.is_symlink() and not getattr(self.root, "is_junction", lambda: False)(),
            "请使用独立的本地数据目录",
        )
        self.lock = exclusive(self.root)
        self.lock.__enter__()
        self.started = True
        try:
            with closing(Ledger(self.root)) as db:
                self._render_account(None, db)
            for label, handler in (
                ("行情", self._stream),
                ("观察账本", self._local),
                ("日线模型", self._learn),
                ("模拟账户", self._demo),
            ):
                t = Thread(name="spot-" + label, target=self._serve, args=(label, handler))
                t.start()
                self.threads.append(t)
        except BaseException:
            self.close()
            raise

    def begin_close(self):
        self.stop.set()
        self.wake.set()
        self.halt("正在安全停止并等待已发送请求", cause="shutdown")

    def close(self):
        self.begin_close()
        for t in self.threads:
            t.join()
        if self.started:
            try:
                self._status(millis())
            finally:
                self.lock.__exit__(None, None, None)
                self.started = False
