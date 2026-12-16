"""Small explicit projection for the offline renderer. No API transport or credentials here."""

import json
import sqlite3
import time

from scripts.spot_demo_feedback_panel import load_panel
from scripts.spot_demo_ledger import LOCAL, DemoError, fresh, round_trip_cost
from scripts.spot_demo_market import SYMBOLS, millis, utc_day
from scripts.spot_demo_time import EXCHANGE_TIME
from scripts.spot_desk_history import History

FIRST = ("BTCUSDT", "ETHUSDT")
WATCH = FIRST + tuple(s for s in SYMBOLS if s not in FIRST)


def subset(obj, allowed):
    return {k: obj[k] for k in allowed.split() if k in obj}


def account(data):
    return subset(data, "connected ready tested free open unresolved")


def book(data, quotes, now):
    safe = subset(
        data,
        "cash inventory nav fee other_fees count uncertain unpriced missed deadline reasons "
        "drawdown gaps equity valued_at",
    )
    stale = any(
        not -2000 <= now - quotes.get(symbol, {}).get("ts", 0) <= 6000
        for symbol in safe.get("inventory", {})
    )
    if safe.get("valued_at") is not None and not 0 <= now - safe["valued_at"] <= 6000:
        stale = True
    if stale or safe.get("unpriced") or safe.get("uncertain"):
        safe["nav"] = None
    safe["stale"] = stale
    return safe


def project(state, now):
    shown = subset(
        state,
        "feed ticks sources learning local_note tape_note demo_note busy armed fault messages checked_at",
    )
    shown.update(now=now, symbols=WATCH, clock=EXCHANGE_TIME.snapshot())
    quotes = shown["quotes"] = {
        s: subset(q, "symbol bid ask bid_qty ask_qty last quote_volume ts change_pct")
        for s, q in state["quotes"].items()
        if s in SYMBOLS
    }
    shown["account"] = a = account(state["account"])
    shown["demo_service"] = subset(state.get("demo_service", {}), "phase last_step read_retries")
    shown["local"] = {k: book(v, quotes, now) for k, v in state["local"].items() if k in LOCAL}
    shown["book"] = book(state["book"], quotes, now) if a["connected"] else {}
    shown["trades"] = {
        k: [subset(t, "ts sym side status amount qty fees px slip ref") for t in rows[-24:]]
        for k, rows in state["trades"].items()
        if k in LOCAL or (k == "demo" and a["connected"])
    }
    tape = state["tape"]
    shown["tape"] = {
        "totals": subset(tape.get("totals", {}), "pending scored missed"),
        "evaluation": subset(tape.get("evaluation", {}), "n mae flat_mae nonzero hit"),
        "rows": {
            s: subset(row, "time trained predicted")
            for s, row in tape.get("rows", {}).items()
            if s in SYMBOLS
        },
    }
    weekly = state["weekly"]
    if weekly.get("decision") != str(utc_day(now)):
        weekly = {}
    shown["weekly"] = subset(
        weekly,
        "cutoff decision weekly outcome device gate targets half reasons values",
    )
    shown["learned"] = (
        subset(state["learned"], "added trained reviewed eligible capital") if weekly else {}
    )
    # Indicative cost from the *current* public book, not an exchange order or a historical fill.
    shown["indicative_cost"] = {}
    for symbol, budget in weekly.get("targets", {}).items():
        if budget and symbol in SYMBOLS:
            try:
                bid, ask = fresh(quotes.get(symbol), symbol, now)
                shown["indicative_cost"][symbol] = float(round_trip_cost(bid, ask))
            except DemoError:
                pass
    return shown


class ViewModel:
    """Refresh prices separately from the larger read-only history."""

    def __init__(self, controller):
        self.controller = controller
        self.history = History(controller.root)
        self.cache = {}

    def render(self, symbol, *, loading=False, error=""):
        if symbol not in WATCH:
            symbol = WATCH[0]
        # Take the time after the snapshot, so the snapshot cannot include future marks.
        state = self.controller.snapshot()
        now = millis()
        payload = project(state, now)
        payload.update(selected=symbol, loading=loading)
        if error:
            payload["fault"] = error
        if not loading:
            feedback = load_panel(self.controller.root, now)
            if feedback:
                payload["feedback"] = feedback
            stamp = time.monotonic()
            cached = self.cache.get(symbol)
            if not cached or not 0 <= stamp - cached[0] < 7 or not 0 <= now - cached[1] < 7500:
                try:
                    self.cache[symbol] = stamp, now, self.history.read(symbol, now)
                except (
                    OSError,
                    ArithmeticError,
                    KeyError,
                    TypeError,
                    ValueError,
                    RuntimeError,
                    sqlite3.Error,
                ):
                    self.cache.pop(symbol, None)
                    payload["history_error"] = "历史采样校验未通过，已隐藏曲线。下次刷新会重新检查。"
            if symbol in self.cache:
                payload["history"] = self.cache[symbol][-1]
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
