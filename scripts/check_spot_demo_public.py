"""Finite public-only integration check. Never reads an account, key, or pilot."""

from collections import Counter
from decimal import Decimal
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from time import monotonic
import json

from scripts.spot_demo_market import BASE, SYMBOLS, market_loop, millis, utc_day
from scripts.spot_demo_model import load_signal
from scripts.spot_demo_ledger import Ledger, LOCAL, paper, fresh, DemoError
from scripts.spot_demo_orders import limit_order
from scripts.spot_demo_quotes import parse_tickers
from scripts.spot_demo_tape import Tape
from scripts.spot_demo_wire import DemoTransport


def check(seconds=735):
    run = (
        BASE
        / "verification"
        / ("public-forward-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    )
    run.mkdir(parents=True, exist_ok=False)
    ledger, tape, stop, mux = Ledger(run), Tape(run), Event(), Lock()
    data, sources, hits = {}, {}, Counter()

    def on_tick(q, name):
        with mux:
            s = q["symbol"]
            if q["ts"] >= data.get(s, {}).get("ts", 0):
                data[s] = q
                sources[s] = name
                hits[name] += 1

    def snapshot():
        with mux:
            return data.copy(), sources.copy(), dict(hits)

    def show(obj):
        print(json.dumps(obj, allow_nan=False, default=str, ensure_ascii=False), flush=True)

    stream = Thread(target=market_loop, args=(stop, on_tick, show))
    start, log_at = monotonic(), 0.0
    stamp = utc_day(millis())
    signal, key = load_signal(stamp)
    verified, states, eligible = set(), {}, {s for s, a in signal["targets"].items() if a}
    tried = set()
    api = DemoTransport()
    try:
        stream.start()
        show(dict(run=str(run), day=str(stamp), key=key, scope="PUBLIC/LOCAL", symbols=sorted(eligible)))
        while monotonic() - start < seconds:
            quotes, src, count = snapshot()
            now = millis()
            tape.update(quotes, src, now)
            if stamp == utc_day(now):
                for who in LOCAL:
                    try:
                        states[who] = paper(ledger, who, signal, key, quotes, now)
                    except DemoError as exc:
                        states[who] = dict(waiting=str(exc))
            for s in sorted({"BTCUSDT", "ETHUSDT"} | eligible):
                if s in tried or not quotes.get(s):
                    continue
                tried.add(s)
                try:
                    server = api.clock()
                    info = api.call("GET", "exchangeInfo", symbol=s)
                    ticker = api.call("GET", "ticker/24hr", symbol=s)
                    book = parse_tickers(ticker, [s], millis(), max_age_ms=6000)[s]
                    public = snapshot()[0][s]
                    ts = millis()
                    bid, ask = fresh(public, s, ts)
                    b, a = fresh(book, s, ts)
                    quote_gap = abs((b + a) / (bid + ask) - 1)
                    order = limit_order(info, book, "BUY", Decimal("50"))
                    show(
                        dict(
                            symbol=s,
                            public_age_ms=ts - public["ts"],
                            demo_age_ms=ts - book["ts"],
                            diff_bp=float(quote_gap * 10000),
                            rules=order["timeInForce"],
                            server=server,
                            gate=quote_gap <= Decimal("0.003") and abs(public["ts"] - book["ts"]) <= 5000,
                        )
                    )
                    verified.add(s)
                except (DemoError, ValueError) as exc:
                    show(dict(symbol=s, blocked=str(exc)))
                    if api.backoff:
                        tried.update(SYMBOLS)
            if monotonic() >= log_at:
                show(
                    dict(
                        elapsed_s=int(monotonic() - start),
                        events=count,
                        seen=len(quotes),
                        fresh=sum(0 <= now - q["ts"] <= 6000 for q in quotes.values()),
                        samples=tape.totals,
                        books={
                            k: [r.get("count"), r.get("nav"), r.get("waiting")] for k, r in states.items()
                        },
                    )
                )
                log_at = monotonic() + 30
            stop.wait(0.6)
        # Missing marks must stay null while a held coin has no valid quote. Verify
        # that the next genuinely fresh exchange event restores the mark; do not
        # retime a tick, forward-fill its price or widen the execution tolerance.
        last = {k: q["ts"] for k, q in quotes.items()}
        held = {x for book in states.values() for x in book.get("inventory", {})}
        held.update(eligible)
        after = millis()
        deadline = monotonic() + 20
        marked = False
        while monotonic() < deadline:
            quotes, src, count = snapshot()
            now = millis()
            valid = True
            details = {}
            for sym in held:
                q = quotes.get(sym, {})
                try:
                    fresh(q, sym, now)
                    why = "ok"
                except DemoError as exc:
                    why, valid = str(exc), False
                details[sym] = dict(
                    age_ms=now - q["ts"] if q else None, reason=why, newer=q.get("ts", 0) > last.get(sym, 0)
                )
                valid = valid and details[sym]["newer"]
            for who in LOCAL:
                states[who] = ledger.summary(who, quotes, now)
                if any(details[s]["reason"] != "ok" for s in states[who]["inventory"]):
                    assert states[who]["nav"] is None
            if valid and all(state["nav"] is not None for state in states.values()):
                marked = True
                break
            stop.wait(0.25)
        show(dict(revaluation_ms=millis() - after, held_market=details, ticks=count, coverage=tape.totals))
        assert marked, "no new valid price for final revaluation"
        stats = dict(
            zip(
                ("matured", "evaluated", "min_lag", "max_lag", "pairs"),
                tape.db.execute("""SELECT count(*),count(error),min(future_event-time),
                         max(future_event-time),count(distinct sym) FROM obs WHERE status='scored'""").fetchone(),
            )
        )
        stats["duplicate_labels"] = tape.db.execute("""SELECT count(*) FROM
            (SELECT sym,future_event FROM obs WHERE future_event IS NOT NULL
             GROUP BY sym,future_event HAVING count(*)>1)""").fetchone()[0]
        stats["short_samples"] = tape.db.execute("""SELECT count(*) FROM
            (SELECT time-lag(time) OVER(PARTITION BY sym ORDER BY time) AS gap FROM obs)
            WHERE gap<60000""").fetchone()[0]
        stats["mae"], stats["static_mae"] = tape.db.execute(
            "SELECT avg(abs(error)),avg(abs(actual)) FROM obs WHERE error IS NOT NULL"
        ).fetchone()
        checks = [db.execute("PRAGMA integrity_check").fetchone()[0] for db in (tape.db, ledger.db)]
        show(
            dict(
                demo_public=sorted(verified), orders_sent=0, receipts=states, labels=stats, integrity=checks
            )
        )
        assert checks == ["ok", "ok"] and verified and set(states) == set(LOCAL)
        assert all(state.get("nav") is not None for state in states.values())
        assert len(quotes) == len(SYMBOLS) and count.get("WebSocket", 0) > 0
        assert stats["matured"] > 0 and stats["evaluated"] > 0 and stats["min_lag"] >= 300000
        assert stats["duplicate_labels"] == stats["short_samples"] == 0 and stats["max_lag"] <= 320000
        assert tape.db.execute("SELECT sum(n) FROM weights").fetchone()[0] == stats["matured"]
    finally:
        stop.set()
        if stream.ident is not None:
            stream.join(35)
        api.disconnect()
        tape.close()
        ledger.close()
        assert not stream.is_alive()


if __name__ == "__main__":
    check()
