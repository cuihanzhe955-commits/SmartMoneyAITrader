"""Prequential Spot Demo quote study. No account, model switch or execution authority.

Every proposal is sealed before seeing its outcome. Grouped predictions in a
single frame share the calibration fitted on strictly earlier frames.
"""

import math
from collections import Counter
from dataclasses import dataclass, field

from scripts.spot_demo_ledger import FEE, SLIP
from scripts.spot_demo_market import SYMBOLS
from scripts.spot_demo_tape import GRACE, HORIZON, INTERVAL

VERSION = "demo-quote-reliability/1"
ENTRY_LAG = 15_000
QUOTE_AGE = 6_000
NOTIONAL = 25
RIDGE = 10 * (10 / 10_000) ** 2
SLIPPAGE = float(SLIP)
MIN_FEE = float(FEE)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def valid_quote(q, seen):
    fields = ("bid", "ask", "bid_qty", "ask_qty", "quote_volume")
    return (
        type(q) is dict
        and type(q.get("ts")) is int
        and 0 <= seen - q["ts"] <= QUOTE_AGE
        and all(number(q.get(k)) and q[k] > 0 for k in fields)
        and q["bid"] < q["ask"]
    )


def valid_forecast(p, requested, seen):
    return (
        type(p) is dict
        and all(type(p.get(k)) is int for k in ("time", "slot", "event", "trained"))
        and p["slot"] == p["time"] // INTERVAL
        and p["trained"] > 0
        and 0 <= p["time"] - p["event"] <= QUOTE_AGE
        and 0 <= requested - p["time"] <= seen - p["time"] <= ENTRY_LAG
        and number(p.get("predicted"))
        and abs(p["predicted"]) <= 0.02
    )


def mid(book):
    return (book["bid"] + book["ask"]) / 2


def cost_factor(fee, slip):
    return (1 - fee) * (1 - slip) / ((1 + fee) * (1 + slip))


@dataclass
class Study:
    """Calibrate amplitude toward zero. No label may train on overlapping horizons per symbol."""

    pending: dict = field(default_factory=dict)
    last_slot: dict = field(default_factory=dict)
    last_exit: dict = field(default_factory=dict)
    last_training: dict = field(default_factory=dict)
    outcomes: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    start: int = 0
    stamp: int = 0
    xx: float = RIDGE
    xy: float = 0.0

    @property
    def scale(self):
        return min(1.0, max(0.0, self.xy / self.xx))

    def step(self, frame):
        t0, t, fee = frame["requested"], frame["seen"], frame["fee"]
        if not (
            type(t0) is int
            and type(t) is int
            and self.stamp < t0 <= t
            and t - t0 <= QUOTE_AGE
            and number(fee)
            and MIN_FEE <= fee < 0.1
        ):
            raise ValueError("invalid capture time or fee")
        if not self.stamp:
            self.start = t0
        self.stamp = t
        books = {s: q for s, q in frame["books"].items() if s in SYMBOLS and valid_quote(q, t)}
        new = []
        # First freeze ALL predictions. Even another symbol's outcome from this
        # response cannot change the forecasts evaluated against it.
        for s, p in sorted(frame["forecasts"].items()):
            if s not in SYMBOLS or not valid_forecast(p, t0, t):
                self.counts["bad_source"] += 1
                continue
            if self.last_slot.get(s, -1) >= p["slot"]:
                continue
            q = books.get(s)
            if not q or q["ts"] < p["time"]:
                self.counts["waiting_entry_ticks"] += 1
                continue
            px = q["ask"]
            liquid = (
                px / q["bid"] <= 1.004 and q["quote_volume"] >= 1_000_000 and q["ask_qty"] * px >= NOTIONAL
            )
            hurdle = px / q["bid"] / cost_factor(fee, SLIPPAGE) - 1
            pred = p["predicted"]
            item = {
                "symbol": s,
                "slot": p["slot"],
                "source_time": p["time"],
                "source_event": p["event"],
                "source_n": p["trained"],
                "seen": t,
                "quote": dict(q),
                "raw": pred,
                "gain": self.scale,
                "calibrated": pred * self.scale,
                "fee": fee,
                "hurdle": hurdle,
                "liquid": liquid,
                "trained": self.counts["updates"],
            }
            self.last_slot[s] = p["slot"]
            self.pending[s, p["slot"]] = item
            self.counts["started"] += 1
            new.append(dict(item, quote=dict(q)))
        for key, row in list(self.pending.items()):
            s = key[0]
            due = row["seen"] + HORIZON
            if t > due + GRACE:
                del self.pending[key]
                self.counts["missed"] += 1
                continue
            if t0 < due:
                continue
            q = books.get(s)
            if not q or q["ts"] < due or q["ts"] <= self.last_exit.get(s, 0):
                continue
            del self.pending[key]
            self.last_exit[s] = q["ts"]
            if fee != row["fee"]:
                self.counts["fee_changed"] += 1
                continue
            entry = row["quote"]
            actual = mid(q) / mid(entry) - 1
            enough = row["liquid"] and q["bid_qty"] >= NOTIONAL / entry["ask"]
            gross = q["bid"] / entry["ask"]
            # Never represent a theoretical top-of-book round trip as an exchange fill.
            net = gross * cost_factor(fee, SLIPPAGE) - 1 if enough else None
            stress = gross * cost_factor(fee, SLIPPAGE * 2) - 1 if enough else None
            update = row["seen"] > self.last_training.get(s, 0)
            if update:
                self.xx += row["raw"] ** 2
                self.xy += row["raw"] * actual
                self.last_training[s] = t
                self.counts["updates"] += 1
            self.outcomes.append(
                dict(
                    row,
                    at=t,
                    exit_ts=q["ts"],
                    exit_bid=q["bid"],
                    exit_ask=q["ask"],
                    actual=actual,
                    train=update,
                    net=net,
                    stress=stress,
                )
            )
            self.counts["scored"] += 1
        return new
