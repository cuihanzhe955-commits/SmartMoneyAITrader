"""Post-decision L1 simulation for frozen shadow forecasts. Never submits orders."""

from __future__ import annotations

import math
from collections import Counter

from scripts import spot_demo_feedback as fb
from scripts.spot_shadow_data import check

PRIMARY = ("raw", "calibrated", "flat", "tcn")
POLICIES = PRIMARY + ("adaptive",)


def estimates(row):
    return dict(
        raw=row["raw"], calibrated=row["calibrated"], flat=0.0, tcn=row["tcn"], adaptive=row["adaptive"]
    )


def decision(row, hurdle, mode):
    prediction = estimates(row)[mode]
    if prediction <= hurdle:
        return "cost"
    if mode == "adaptive":
        if row["shock"]["flags"]:
            return "shock_or_incomplete"
        if row["p_up"] <= 0.5 or prediction - row["disagreement_bp"] / 1e4 <= hurdle:
            return "uncertain"
    return "eligible"


def visible(q, seen):
    return isinstance(q, dict) and fb.valid_quote(q, seen)


class Account:
    """A time-ordered, unlevered ledger. A thin exit cannot silently disappear."""

    def __init__(self, mode, capital):
        self.mode = mode
        self.capital = capital
        self.cash = [capital, capital]
        self.open = {}
        self.trades = []
        self.reasons = Counter()
        self.high = [capital, capital]
        self.drawdown = [0.0, 0.0]
        self.bad_marks = 0
        self.blocked = False
        self.closed_here = set()

    def submit(self, row, q, frame, hurdle):
        sym = row["symbol"]
        reason = decision(row, hurdle, self.mode)
        if reason != "eligible":
            self.reasons[reason] += 1
            return
        if self.blocked or sym in self.open or sym in self.closed_here:
            self.reasons["in_flight"] += 1
            return
        if (
            q["ask"] / q["bid"] > 1.004
            or q["quote_volume"] < 1_000_000
            or q["ask_qty"] * q["ask"] < fb.NOTIONAL
        ):
            self.reasons["entry_depth"] += 1
            return
        fee = row["fee"]
        qty = fb.NOTIONAL / q["ask"] / (1 + fb.SLIPPAGE) / (1 + fee)
        # Same side, time, quote and units in both cost scenarios.
        paid = [qty * q["ask"] * (1 + fb.SLIPPAGE * i) * (1 + fee) for i in (1, 2)]
        if any(cost > free for cost, free in zip(paid, self.cash)):
            self.reasons["cash"] += 1
            return
        for i, cost in enumerate(paid):
            self.cash[i] -= cost
        self.open[sym] = dict(
            symbol=sym,
            slot=row["slot"],
            qty=qty,
            paid=paid,
            fee=fee,
            ready=row["ready"],
            entry=frame["seen"],
            entry_event=q["ts"],
            ask=q["ask"],
            hurdle=hurdle,
            forecast=estimates(row)[self.mode],
        )
        self.reasons["opened"] += 1

    @staticmethod
    def proceeds(pos, bid):
        return [pos["qty"] * bid * (1 - fb.SLIPPAGE * i) * (1 - pos["fee"]) for i in (1, 2)]

    def close_due(self, frame):
        self.closed_here.clear()
        now = frame["seen"]
        for s, pos in list(self.open.items()):
            q = frame["books"].get(s)
            due = pos["entry"] + fb.HORIZON
            if pos.get("unmatched"):
                continue
            if now > due + fb.GRACE or frame["fee"] != pos["fee"]:
                pos["unmatched"] = True
                self.blocked = True
                self.reasons["unknown_exit"] += 1
                continue
            if frame["requested"] < due or not visible(q, now) or q["ts"] < due or q["bid_qty"] < pos["qty"]:
                continue
            received = self.proceeds(pos, q["bid"])
            for i, v in enumerate(received):
                self.cash[i] += v
            pnl = [v - c for v, c in zip(received, pos["paid"])]
            raw = pos["qty"] * (q["bid"] - pos["ask"])
            slips = pos["qty"] * (q["bid"] + pos["ask"]) * fb.SLIPPAGE
            fees = pos["fee"] * (pos["paid"][0] / (1 + pos["fee"]) + received[0] / (1 - pos["fee"]))
            check(abs(pnl[0] - (raw - slips - fees)) < 1e-8, "unbalanced trade")
            self.trades.append(
                dict(
                    **pos,
                    exit_at=now,
                    exit_event=q["ts"],
                    bid=q["bid"],
                    pnl=pnl,
                    before_cost=raw,
                    fees=fees,
                    slippage=slips,
                )
            )
            self.closed_here.add(s)
            del self.open[s]

    def mark(self, frame):
        nav = list(self.cash)
        for s, pos in self.open.items():
            q = frame["books"].get(s)
            if not visible(q, frame["seen"]) or q["bid_qty"] < pos["qty"]:
                self.bad_marks += 1
                return
            for i, v in enumerate(self.proceeds(pos, q["bid"])):
                nav[i] += v
        for i, v in enumerate(nav):
            self.high[i] = max(self.high[i], v)
            self.drawdown[i] = max(self.drawdown[i], 1 - v / self.high[i])

    def report(self):
        out = dict(
            completed=len(self.trades),
            unresolved=len(self.open),
            reasons=dict(self.reasons),
            mark_gaps=self.bad_marks,
            unpriced=bool(self.open),
            trades=self.trades,
            pending=list(self.open.values()),
        )
        for i, k in enumerate(("base", "stress")):
            values = [r["pnl"][i] for r in self.trades]
            net = math.fsum(values)
            check(
                abs(self.cash[i] + sum(pos["paid"][i] for pos in self.open.values()) - self.capital - net)
                < 1e-7,
                "cash/receipt mismatch",
            )
            out[k] = dict(
                net_usdt=None if self.open else net,
                realized_usdt=net,
                without_best=net - max(values) if values and not self.open else None,
                drawdown_pct=None if self.open or self.bad_marks else 100 * self.drawdown[i],
                observed_drawdown_pct=100 * self.drawdown[i],
                cash=self.cash[i],
                positive=sum(v > 0 for v in values),
            )
        return out


def simulate(rows, frames, p):
    """Entry check never sees a future exit: iterate frames once, across all policies."""
    ledgers = {k: Account(k, p["capital"]) for k in POLICIES}
    qmap = {}
    for r in rows:
        key = r["symbol"], r["slot"]
        check(key not in qmap, "duplicate signal")
        if r["ready"] + p["price_delay_ms"] < p["entry_before"]:
            qmap[key] = r
    queue = iter(sorted(qmap.values(), key=lambda a: (a["ready"], a["symbol"])))
    upcoming = next(queue, None)
    waiting, reasons = [], Counter()
    last = 0
    opportunities = []
    for frame in frames:
        req, now = frame["requested"], frame["seen"]
        check(
            last < req <= now and now - req <= fb.QUOTE_AGE and fb.MIN_FEE <= frame["fee"] < 0.1,
            "frame clock or fee",
        )
        last = now
        for ledger in ledgers.values():
            ledger.close_due(frame)
        while upcoming is not None and upcoming["ready"] + p["price_delay_ms"] <= req:
            waiting.append(upcoming)
            upcoming = next(queue, None)
        stay = []
        for r in waiting:
            q = frame["books"].get(r["symbol"])
            if now >= p["entry_before"] or now - r["ready"] > p["max_entry_delay_ms"]:
                reasons["no_later_quote"] += 1
                continue
            if frame["fee"] != r["fee"]:
                reasons["fee_changed"] += 1
                continue
            if not visible(q, now) or q["ts"] < r["ready"] + p["price_delay_ms"]:
                stay.append(r)
                continue
            hurdle = q["ask"] / q["bid"] / fb.cost_factor(r["fee"], fb.SLIPPAGE) - 1
            opportunities.append((r["symbol"], r["slot"], now, hurdle))
            reasons["quoted"] += 1
            for ledger in ledgers.values():
                ledger.submit(r, q, frame, hurdle)
        waiting = stay
        for ledger in ledgers.values():
            ledger.mark(frame)
    reasons["incomplete"] = len(qmap) - sum(reasons.values())
    return dict(
        opportunities=len(qmap),
        coverage=dict(reasons),
        average_hurdle_bp=1e4 * sum(row[3] for row in opportunities) / len(opportunities)
        if opportunities
        else None,
        ledgers={k: v.report() for k, v in ledgers.items()},
    )
