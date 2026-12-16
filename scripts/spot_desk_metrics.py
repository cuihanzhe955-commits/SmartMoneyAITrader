"""Minute-mark drawdown on the existing two local paper ledgers. Never queries a Demo identity."""

import math
from collections import deque

from scripts.spot_demo_ledger import LOCAL


class PaperMarks:
    def __init__(self, owner):
        if owner not in LOCAL:
            raise ValueError("not a paper ledger")
        self.owner = owner
        self.cursor = -1
        self.peak = 10_000.0
        self.loss = 0.0
        self.tail = deque(maxlen=180)
        self.gaps = 0

    def update(self, db, now, current):
        # Marks use INSERT OR IGNORE, unique owner/minute. Stream only new marks on the writer thread.
        for minute, ts, nav in db.execute(
            "SELECT minute,ts,nav FROM marks WHERE owner=? AND minute>? AND ts<=? ORDER BY minute",
            (self.owner, self.cursor, now),
        ):
            if ts // 60000 != minute or not math.isfinite(nav) or nav < 0:
                raise ValueError("模拟净值记录异常")
            if self.cursor >= 0 and minute > self.cursor + 1:
                self.gaps += 1
            self.cursor = minute
            self.peak = max(self.peak, nav)
            self.loss = max(self.loss, 1 - nav / self.peak)
            self.tail.append((ts, nav))
        # Missing minutes are not interpolated. Current estimates never rewrite historical marks.
        return {
            "equity": list(self.tail),
            "drawdown": self.loss if self.tail else None,
            "gaps": self.gaps,
            "valued_at": now if current is not None else None,
        }
