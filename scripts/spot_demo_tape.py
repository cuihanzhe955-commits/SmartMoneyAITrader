"""Prequential five-minute forecasts. Public observations only; no trade authority."""

from pathlib import Path
import json
import math
import sqlite3

from scripts.spot_demo_ledger import fresh, require, DemoError, FEE, SLIP
from scripts.spot_demo_market import BASE, SYMBOLS

HORIZON = 300_000
GRACE = 20_000
INTERVAL = 60_000
WIDTH = 5
VERSION = "public-bbo-nlms/1"


def vector(q, last):
    bid, ask = float(q["bid"]), float(q["ask"])
    size_b, size_a = float(q["bid_qty"]), float(q["ask_qty"])
    mid = (ask + bid) / 2

    def squash(x):
        return math.tanh(1000 * x)

    x = [
        1.0,
        (size_b - size_a) / (size_b + size_a),
        squash(ask / bid - 1),
        squash(float(q["last"]) / mid - 1),
        squash(mid / last - 1) if last else 0.0,
    ]
    require(all(math.isfinite(v) for v in x), "盘口特征无效")
    return x, mid


def predict(weights, x):
    require(len(weights) == len(x) == WIDTH, "短周期模型结构有误")
    y = sum(a * b for a, b in zip(weights, x))
    require(math.isfinite(y), "短周期预测无效")
    return min(0.02, max(-0.02, y))


def learn(weights, x, actual):
    # Gradient limiter affects the new weights only. Outcomes and errors are not clipped.
    err = actual - predict(weights, x)
    step = 0.08 * max(-0.02, min(0.02, err)) / (0.25 + sum(t * t for t in x))
    return [w + step * s for w, s in zip(weights, x)]


class Tape:
    """Exactly one sample per symbol/minute. Update only after an observed future bid."""

    def __init__(self, root=BASE):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "public-5m.sqlite3"
        require(not path.is_symlink() and not root.is_symlink(), "行情记录目录异常")
        self.db = sqlite3.connect(path, timeout=3)
        self.db.row_factory = sqlite3.Row
        try:
            require(self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal", "行情账本缺少 WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS weights(
                sym TEXT PRIMARY KEY, version TEXT NOT NULL, n INTEGER NOT NULL, params TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS obs(
                sym TEXT NOT NULL, slot INTEGER NOT NULL, time INTEGER NOT NULL, event INTEGER NOT NULL,
                src TEXT NOT NULL, bid REAL NOT NULL, ask REAL NOT NULL, mid REAL NOT NULL,
                x TEXT NOT NULL, trained INTEGER NOT NULL, predicted REAL, status TEXT NOT NULL,
                at INTEGER, future_event INTEGER, future_bid REAL, future_ask REAL,
                actual REAL, net REAL, error REAL,
                PRIMARY KEY(sym,slot));
            CREATE INDEX IF NOT EXISTS waiting ON obs(time) WHERE status='pending';
            CREATE INDEX IF NOT EXISTS evaluated ON obs(time,sym) WHERE error IS NOT NULL;
            CREATE INDEX IF NOT EXISTS outcomes ON obs(sym,future_event) WHERE future_event IS NOT NULL;
            """)
            require(self.db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "行情账本校验失败")
            self.last = {
                s: self.db.execute(
                    "SELECT * FROM obs WHERE sym=? ORDER BY slot DESC LIMIT 1", (s,)
                ).fetchone()
                for s in SYMBOLS
            }
            last_score = self.db.execute("SELECT max(at) FROM obs").fetchone()[0] or 0
            self.stamp = max(last_score, max((r["time"] for r in self.last.values() if r), default=0))
            self.due = self._due()
            self.totals = dict(self.db.execute("SELECT status,count(*) FROM obs GROUP BY status"))
            self._scored = None
            self._summary = {}
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    def _due(self):
        t = self.db.execute("SELECT min(time) FROM obs WHERE status='pending'").fetchone()[0]
        return t + HORIZON if t is not None else None

    def _state(self, sym):
        row = self.db.execute("SELECT * FROM weights WHERE sym=?", (sym,)).fetchone()
        if row is None:
            return 0, [0.0] * WIDTH
        require(row["version"] == VERSION, "短周期模型版本有误")
        return row["n"], json.loads(row["params"])

    def _settle(self, row, q, now):
        s, due = row["sym"], row["time"] + HORIZON
        if now > due + GRACE:
            self.db.execute("UPDATE obs SET status='missed' WHERE sym=? AND slot=?", (s, row["slot"]))
            return "missed"
        if not q or q["ts"] < due or q["ts"] > now or q["ts"] < row["event"] + HORIZON:
            return None
        # Check inside the same writer transaction, including outcomes consumed
        # earlier in this batch. A pending pair from an older app waits for a
        # distinct exchange event; it must never teach twice from one quote.
        if self.db.execute(
            "SELECT 1 FROM obs WHERE sym=? AND future_event>=? LIMIT 1", (s, q["ts"])
        ).fetchone():
            return None
        bid, ask = float(q["bid"]), float(q["ask"])
        actual = (bid + ask) / (2 * row["mid"]) - 1
        net = bid / row["ask"] * float((1 - SLIP) * (1 - FEE) / ((1 + SLIP) * (1 + FEE))) - 1
        n, weights = self._state(s)
        updated = learn(weights, json.loads(row["x"]), actual)
        error = None if row["predicted"] is None else actual - row["predicted"]
        self.db.execute(
            """UPDATE obs SET status='scored', at=?, future_event=?, future_bid=?,
                        future_ask=?, actual=?, net=?, error=? WHERE sym=? AND slot=?""",
            (now, q["ts"], bid, ask, actual, net, error, s, row["slot"]),
        )
        self.db.execute(
            "INSERT OR REPLACE INTO weights VALUES(?,?,?,?)",
            (s, VERSION, n + 1, json.dumps(updated, allow_nan=False)),
        )
        return "scored"

    def update(self, quotes, sources, now):
        require(type(now) is int and now >= self.stamp, "系统时间回退，短周期学习暂停")
        slot = now // INTERVAL
        good, new = {}, []
        for s in SYMBOLS:
            q = quotes.get(s)
            if not q or sources.get(s) not in ("REST", "WebSocket"):
                continue
            try:
                fresh(q, s, now)
            except DemoError:
                continue
            if q["ts"] > now:
                continue
            good[s] = q
            last = self.last[s]
            if not last or (now - last["time"] >= INTERVAL and last["event"] < q["ts"]):
                new.append(s)
        if not new and (self.due is None or now < self.due):
            return
        delta = {"pending": len(new), "scored": 0, "missed": 0}
        saved = {}
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for row in self.db.execute(
                "SELECT * FROM obs WHERE status='pending' AND time<=? ORDER BY time", (now - HORIZON,)
            ).fetchall():
                status = self._settle(row, good.get(row["sym"]), now)
                if status:
                    delta[status] += 1
                    delta["pending"] -= 1
            for s in new:
                q, prev = good[s], self.last[s]
                prior = prev["mid"] if prev and prev["slot"] == slot - 1 else None
                x, mid = vector(q, prior)
                n, weights = self._state(s)
                y = predict(weights, x) if n else None
                self.db.execute(
                    """INSERT INTO obs (sym,slot,time,event,src,bid,ask,mid,x,trained,predicted,status)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,'pending')""",
                    (
                        s,
                        slot,
                        now,
                        q["ts"],
                        sources[s],
                        float(q["bid"]),
                        float(q["ask"]),
                        mid,
                        json.dumps(x, allow_nan=False),
                        n,
                        y,
                    ),
                )
                saved[s] = self.db.execute("SELECT * FROM obs WHERE sym=? AND slot=?", (s, slot)).fetchone()
        self.last.update(saved)
        self.stamp = now
        self.due = self._due()
        for name, v in delta.items():
            self.totals[name] = self.totals.get(name, 0) + v

    def snapshot(self):
        if self._scored != self.totals.get("scored", 0):
            # Prequential scores only: cold-start observations have no prediction.
            stats = self.db.execute("""SELECT count(*), avg(abs(error)), avg(abs(actual)),
                sum(CASE WHEN predicted*actual>0 THEN 1 ELSE 0 END),
                sum(CASE WHEN predicted*actual<>0 THEN 1 ELSE 0 END)
                FROM (SELECT error, actual, predicted FROM obs WHERE error IS NOT NULL
                      ORDER BY time DESC,sym DESC LIMIT 1440)""").fetchone()
            self._summary = dict(
                n=stats[0],
                mae=stats[1],
                flat_mae=stats[2],
                nonzero=stats[4] or 0,
                hit=stats[3] / stats[4] if stats[4] else None,
            )
            self._scored = self.totals.get("scored", 0)
        return dict(
            totals=dict(self.totals),
            evaluation=dict(self._summary),
            rows={
                s: dict(time=r["time"], trained=r["trained"], predicted=r["predicted"])
                for s, r in self.last.items()
                if r
            },
        )
