"""Trade intent and receipt ledger for a dedicated virtual account, never real funds."""

from decimal import Decimal, InvalidOperation
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from scripts.spot_demo_market import SYMBOLS, SPAN, BASE, utc_day
from scripts.spot_demo_model import verify_signal
from scripts.spot_demo_wire import DemoError
from scripts.weekly_learning_store import digest, encode

ZERO = Decimal(0)
STEP = 7 * SPAN
LOCAL = ("paper.ai", "paper.half")
CLOSED = ("FILLED", "EXPIRED", "CANCELED", "REJECTED", "EXPIRED_IN_MATCH")
MAX_NOTIONAL = Decimal("800")
MAX_TICKET = Decimal("75")
FEE = Decimal("0.001")
SLIP = Decimal("0.0015")
RULE = "spot-sandbox-7d/1"


def require(test, reason):
    if not test:
        raise DemoError(reason)


def dec(v, positive=False):
    if isinstance(v, bool) or not isinstance(v, (str, int, Decimal, float)):
        raise DemoError("模拟盘数量类型错误")
    try:
        n = Decimal(str(v))
    except InvalidOperation:
        raise DemoError("模拟盘数量无法解析") from None
    require(
        n.is_finite() and n >= 0 and (not positive or n > 0) and n < Decimal("1e20"), "模拟盘报价或金额无效"
    )
    return n


def fmt(x):
    return format(x, "f")


def fresh(q, s, ts, *, age=6000):
    require(
        s in SYMBOLS
        and q
        and q.get("symbol") == s
        and type(q.get("ts")) is int
        and -2000 <= ts - q["ts"] <= age,
        "行情过期或缺失",
    )
    bid, ask = dec(q["bid"], True), dec(q["ask"], True)
    require(bid < ask and ask / bid <= Decimal("1.004"), "盘口价差过大")
    require(dec(q["quote_volume"], True) >= 1_000_000, "24 小时成交额不足")
    return bid, ask


def round_trip_cost(bid, ask, fee=FEE):
    return (ask / bid) * (1 + SLIP) * (1 + fee) / ((1 - SLIP) * (1 - fee)) - 1


def candidates(signal, quotes, ts, *, half=False, fee=FEE):
    verify_signal(signal, utc_day(ts))
    targets, reasons = {}, {}
    for s, nominal in signal["half" if half else "targets"].items():
        if not nominal:
            continue
        bid, ask = fresh(quotes.get(s), s, ts)
        if not half:
            raw, _, corrected = signal["values"]["weekly_return"][s]
            raw_dip, _, corrected_dip = signal["values"]["adverse"][s]
            dip = max(raw_dip, corrected_dip)
            costs = round_trip_cost(bid, ask, fee)
            if min(raw, corrected) <= float(costs):
                reasons[s] = "预测未覆盖双边成本与价差"
                continue
            if min(raw_dip, corrected_dip) < 0 or dip > 1 or dec(dip) * dec(nominal) > Decimal("10"):
                reasons[s] = "预计单币下探损失超过 10 USDT"
                continue
        targets[s] = dec(nominal, True)
    require(sum(targets.values(), ZERO) <= MAX_NOTIONAL, "超出模拟预算")
    return targets, reasons


def owner(uid):
    require(type(uid) is int and uid > 0, "模拟账户缺少稳定身份，拒绝自动执行")
    return "demo." + digest(("SMAT-demo-v1/" + str(uid)).encode())


class Ledger:
    """One independent DB. Fills from partially filled IOC orders count once, after reconciliation."""

    def __init__(self, root=BASE):
        folder = Path(root)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "simulated.sqlite3"
        require(not folder.is_symlink() and not path.is_symlink(), "模拟账本路径异常")
        self.db = sqlite3.connect(path, timeout=4)
        self.db.row_factory = sqlite3.Row
        try:
            mode = self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            self.db.execute("PRAGMA synchronous=FULL")
            require(
                mode == "wal" and self.db.execute("PRAGMA synchronous").fetchone()[0] == 2,
                "无法保证账本持久性",
            )
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS cycles(
                owner TEXT NOT NULL, day TEXT NOT NULL, started INTEGER NOT NULL, deadline INTEGER NOT NULL,
                signal TEXT NOT NULL, details TEXT NOT NULL, PRIMARY KEY(owner,day));
            CREATE TABLE IF NOT EXISTS intents(
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, day TEXT NOT NULL, sym TEXT NOT NULL,
                side TEXT NOT NULL, ts INTEGER NOT NULL, qty TEXT NOT NULL, px TEXT NOT NULL,
                status TEXT NOT NULL, evidence TEXT, part INTEGER NOT NULL DEFAULT 0,
                UNIQUE(owner, day, sym, side, part));
            CREATE INDEX IF NOT EXISTS intents_scope ON intents(owner,ts);
            CREATE TABLE IF NOT EXISTS marks(
                owner TEXT NOT NULL, minute INTEGER NOT NULL, ts INTEGER NOT NULL, nav REAL NOT NULL,
                PRIMARY KEY(owner,minute));
            """)
            require(self.db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "模拟账本损坏")
        except Exception:
            self.db.close()
            raise

    @contextmanager
    def atomic(self):
        if self.db.in_transaction:
            yield
        else:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield

    def close(self):
        self.db.close()

    def latest(self, who):
        return self.db.execute(
            "SELECT * FROM cycles WHERE owner=? ORDER BY started DESC LIMIT 1", (who,)
        ).fetchone()

    def begin(self, who, signal, key, ts, quotes, fee=FEE, *, carry=None):
        verify_signal(signal, utc_day(ts))
        require(key == digest(encode(signal)), "模型摘要不符")
        last = self.latest(who)
        carry = carry or {}
        require(
            not last or (ts >= last["deadline"] and self.allocation(who)[1] == carry),
            "上一轮还有仓位或未结束",
        )
        require(not self.uncertain(who), "有待对账订单")
        target, reasons = candidates(signal, quotes, ts, half=who == "paper.half", fee=fee)
        if carry:
            require(last and who.startswith("demo."), "只有已对账的模拟账户可保留零头")
            value = {s: dec(q, True) * fresh(quotes.get(s), s, ts)[1] for s, q in carry.items()}
            require(
                max(value.values()) <= 1 and sum(value.values()) + sum(target.values()) <= MAX_NOTIONAL,
                "保留余额超过模拟预算，请先核对",
            )
        data = dict(
            target={s: fmt(v) for s, v in target.items()},
            reasons=reasons,
            rule=RULE,
            model=signal["model"],
            source=signal["source"],
            fee=fmt(fee),
            carry={s: fmt(q) for s, q in carry.items()},
        )
        with self.atomic():
            self.db.execute(
                "INSERT INTO cycles VALUES (?,?,?,?,?,?)",
                (
                    who,
                    signal["decision"],
                    ts,
                    ts + STEP if target else (ts // SPAN + 1) * SPAN,
                    key,
                    json.dumps(data),
                ),
            )
        return self.latest(who)

    def rows(self, who, day=None):
        clause, args = ("", (who,)) if day is None else (" AND day=?", (who, day))
        return self.db.execute(
            "SELECT * FROM intents WHERE owner=?" + clause + " ORDER BY ts, rowid", args
        ).fetchall()

    def uncertain(self, who=None):
        q = "SELECT * FROM intents WHERE evidence IS NULL"
        if who is None:
            return self.db.execute(q + " AND owner LIKE 'demo.%'").fetchall()
        return self.db.execute(q + " AND owner=?", (who,)).fetchall()

    def intent_id(self, who, cycle, s, side):
        """Each confirmed terminal residual has a distinct, bounded exit identity."""
        parts = []
        if side == "SELL" and who.startswith("demo."):
            parts = [x for x in self.rows(who, cycle["day"]) if x["sym"] == s and x["side"] == "SELL"]
            require(all(r["evidence"] and r["status"] in CLOSED for r in parts), "卖出回报尚未完整")
            require(len(parts) < 3, "该模拟仓位已尝试三次退出，停止自动处理并核对余额")
        key = [RULE, who, cycle["day"], s, side]
        if parts:
            key.extend((len(parts), parts[-1]["id"]))
        return "smatD" + digest(encode(key))[:27], len(parts)

    def record(self, who, cycle, s, side, ts, qty, px, *, expected=None):
        require(cycle["owner"] == who and s in SYMBOLS and side in ("BUY", "SELL"), "模拟委托归属不符")
        qty, px = dec(qty, True), dec(px, True)
        require(
            not self.uncertain(who) and ts >= cycle["started"] and self.latest(who)["day"] == cycle["day"],
            "时序异常或尚待对账",
        )
        cash, positions, _, _ = self.allocation(who)
        if side == "BUY":
            cap = dec(json.loads(cycle["details"])["target"].get(s), True)
            require(
                ts < cycle["started"] + 120_000
                and cycle["day"] == str(utc_day(ts))
                and qty * px <= min(cap, MAX_TICKET) + Decimal("1e-12")
                and cash >= qty * px * Decimal("1.01"),
                "委托预算或入场时限不符",
            )
        else:
            require(ts >= cycle["deadline"] and qty <= positions.get(s, ZERO), "仅可到期卖出本实验持仓")
        with self.atomic():
            cid, part = self.intent_id(who, cycle, s, side)
            require(expected is None or expected == cid, "模拟委托编号已变化")
            require(not self.uncertain(who), "尚有未对账委托")
            if side == "SELL":
                require(qty <= self.allocation(who)[1].get(s, ZERO), "模拟剩余持仓已变化")
            self.db.execute(
                "INSERT INTO intents VALUES(?,?,?,?,?,?,?,?,?,NULL,?)",
                (cid, who, cycle["day"], s, side, ts, fmt(qty), fmt(px), "INTENT", part),
            )
        return self.db.execute("SELECT * FROM intents WHERE id=?", (cid,)).fetchone()

    def reconcile(self, row, status, proof=None):
        if proof is not None:
            require(status in CLOSED, "不能把未完成的委托记为成交")
            payload = encode(proof).decode()
        else:
            require(
                status in ("UNKNOWN", "NEW", "PARTIALLY_FILLED", "PENDING_NEW", "PENDING_CANCEL"),
                "订单状态未知",
            )
            payload = None
        with self.atomic():
            cur = self.db.execute(
                "UPDATE intents SET status=?,evidence=? WHERE owner=? AND id=? AND evidence IS NULL",
                (status, payload, row["owner"], row["id"]),
            )
            require(cur.rowcount == 1, "订单已对账，不允许重复记账")

    def allocation(self, who):
        cash, inventory, fees, other = Decimal("10000"), {}, ZERO, {}
        for row in self.rows(who):
            if not row["evidence"]:
                continue
            s = row["sym"]
            receipt = json.loads(row["evidence"])
            flow = 1 if row["side"] == "BUY" else -1
            units, quote = dec(receipt["qty"]), dec(receipt["quote"])
            inventory[s] = inventory.get(s, ZERO) + flow * units
            cash -= flow * quote
            for asset, amount in receipt["fees"].items():
                value = dec(amount)
                if asset == "USDT":
                    cash -= value
                    fees += value
                elif asset == s[:-4]:
                    inventory[s] -= value
                    if value:
                        other[asset] = other.get(asset, ZERO) + value
                elif value:
                    other[asset] = other.get(asset, ZERO) + value
            require(inventory[s] >= 0 and cash >= 0, "模拟库存或资金异常")
        return cash, {s: q for s, q in inventory.items() if q > 0}, fees, other

    def summary(self, who, quotes, ts):
        cash, inventory, fees, other = self.allocation(who)
        cycle = self.latest(who)
        pending = len(self.uncertain(who))
        unpriced = sorted(
            {
                asset
                for r in self.rows(who)
                if r["evidence"]
                for asset, v in json.loads(r["evidence"])["fees"].items()
                if asset not in ("USDT", r["sym"][:-4]) and dec(v) > 0
            }
        )
        nav = None
        if cycle and not pending and not unpriced:
            try:
                nav = float(
                    cash + sum(qty * fresh(quotes.get(s), s, ts)[0] for s, qty in inventory.items())
                )
            except DemoError:
                nav = None
        if nav is not None:
            with self.atomic():
                self.db.execute("INSERT OR IGNORE INTO marks VALUES(?,?,?,?)", (who, ts // 60000, ts, nav))
        missed = []
        if cycle and ts >= cycle["started"] + 120000:
            tried = {r["sym"] for r in self.rows(who, cycle["day"]) if r["side"] == "BUY"}
            missed = sorted(set(json.loads(cycle["details"])["target"]) - tried)
        return dict(
            cash=fmt(cash),
            inventory={s: fmt(q) for s, q in inventory.items()},
            nav=nav,
            fee=fmt(fees),
            other_fees={k: fmt(v) for k, v in other.items()},
            count=len(self.rows(who)),
            uncertain=pending,
            unpriced=unpriced,
            missed=missed,
            deadline=cycle["deadline"] if cycle else None,
            reasons=json.loads(cycle["details"])["reasons"] if cycle else {},
        )


def paper(ledger, who, signal, key, quotes, ts):
    """Simulate at the displayed side, capped by top-of-book size. Never synthesize depth."""
    require(who in LOCAL, "本地模拟标识无效")
    cycle = ledger.latest(who)
    if cycle and ts >= cycle["deadline"]:
        for s, qty in ledger.allocation(who)[1].items():
            bid, _ = fresh(quotes.get(s), s, ts)
            require(dec(quotes[s]["bid_qty"], True) >= qty, "买盘数量不足，等待足量报价退出")
            with ledger.atomic():
                _paper_fill(ledger, who, cycle, s, "SELL", ts, qty, bid, bid * (1 - SLIP))
        cycle = None
    if not cycle and signal:
        with ledger.atomic():
            cycle = ledger.begin(who, signal, key, ts, quotes)
            for s, value in json.loads(cycle["details"])["target"].items():
                _, ask = fresh(quotes.get(s), s, ts)
                px = ask * (1 + SLIP)
                qty = min(dec(value, True) / px, dec(quotes[s]["ask_qty"], True))
                _paper_fill(ledger, who, cycle, s, "BUY", ts, qty, ask, px)
    return ledger.summary(who, quotes, ts)


def _paper_fill(ledger, who, cycle, symbol, side, ts, qty, ref, px):
    row = ledger.record(who, cycle, symbol, side, ts, qty, px)
    quote = qty * px
    ledger.reconcile(
        row,
        "FILLED",
        dict(
            qty=fmt(qty),
            quote=fmt(quote),
            ref=fmt(ref),
            fees={"USDT": fmt(FEE * quote)},
            slippage=fmt(abs(px - ref) * qty),
            environment="local_paper",
        ),
    )
