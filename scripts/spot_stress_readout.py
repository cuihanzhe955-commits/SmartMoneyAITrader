"""Pure matched-week tests and independent 12-hour cash-flow reconstruction."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from math import fsum, isclose, isfinite

from scripts.spot_model_store import require as check

MINUTE = 60_000
ARMS = ("spread", "choice", "factor")
COSTS = {
    "capital": 400,
    "ticket": 25,
    "fee_bps_each": 10,
    "slip_bps_each": 15,
    "stress_slip_bps_each": 30,
}
LEVELS = {"base": 0.0015, "stress": 0.003}


def number(x):
    return type(x) in (float, int) and isfinite(x)


def near(a, b):
    check(
        number(a) and number(b) and isclose(a, b, abs_tol=1e-7, rel_tol=1e-11),
        "cash-flow mismatch",
    )


def paired_weeks(base, stress):
    """Compare both independent leave-outs and the regular winner under doubled slip."""
    check(
        isinstance(base, dict)
        and isinstance(stress, dict)
        and base.keys() == stress.keys(),
        "unpaired entry weeks",
    )
    for table in (base, stress):
        for k, v in table.items():
            check(
                isinstance(k, str) and len(k) == 8 and k[4:6] == "-W" and number(v),
                "bad weekly value",
            )
            datetime.fromisocalendar(int(k[:4]), int(k[-2:]), 1)
    keys = sorted(base)
    regular = max(keys, key=base.get, default=None)
    stressed = max(keys, key=stress.get, default=None)

    def leave_out(data, week):
        return fsum(data[k] for k in keys if k != week) if len(keys) > 1 else None

    first = leave_out(base, regular)
    same = leave_out(stress, regular)
    second = leave_out(stress, stressed)
    ok = bool(
        len(keys) > 1
        and min(fsum(base.values()), fsum(stress.values()), first, same, second) > 0
    )
    return {
        "regular_week": regular,
        "stress_week": stressed,
        "base_ex": first,
        "same_week_ex": same,
        "stress_ex": second,
        "robust": ok,
    }


def device_counts(members, *, epochs, stride):
    """Count optimizer updates, including a possible short last block in each epoch."""
    check(
        isinstance(members, list)
        and members
        and type(epochs) is int
        and epochs > 0
        and type(stride) is int
        and stride > 0,
        "invalid optimizer schedule",
    )
    total = {"cpu": 0, "cuda": 0}
    seen = set()
    for member in members:
        check(
            isinstance(member, dict)
            and type(member.get("seed")) is int
            and member["seed"] not in seen,
            "duplicate or invalid seed",
        )
        seen.add(member["seed"])
        saved, devices = member.get("steps"), member.get("devices")
        check(
            isinstance(saved, dict)
            and saved.keys() == total.keys()
            and all(type(v) is int and v >= 0 for v in saved.values())
            and isinstance(devices, list)
            and devices,
            "invalid device report",
        )
        per, rem = divmod(sum(saved.values()), epochs)
        blocks = (per + stride - 1) // stride
        check(
            per > 0 and rem == 0 and len(devices) == epochs * blocks,
            "invalid block count",
        )
        actual = {"cpu": 0, "cuda": 0}
        for index, device in enumerate(devices):
            check(device in ("cpu", "cuda"), "unexpected optimizer device")
            actual[device] += min(stride, per - (index % blocks) * stride)
        check(actual == saved, "optimizer record mismatch")
        for k in total:
            total[k] += actual[k]
    return total


def ledger(rows, slip, prices, *, omit=None):
    """Revalue every minute against independent, already validated archive closes."""
    cash = peak = 400.0
    dd = 0.0
    earliest = 0
    weekly = defaultdict(list)
    fields = defaultdict(list)
    wins = 0
    for ticket in rows:
        t = ticket["time"]
        when = datetime.fromtimestamp(t / 1000, UTC)
        y, w, _ = when.isocalendar()
        week = f"{y:04d}-W{w:02d}"
        check(
            t % 14_400_000 == 0
            and t >= earliest
            and ticket["week"] == week
            and ticket["entry_ms"] == t + MINUTE
            and ticket["exit_ms"] == t + 721 * MINUTE
            and ticket.get("hold_minutes", 720) == 720,
            "bad hold, overlap or entry week",
        )
        earliest = t + 720 * MINUTE
        if week == omit:
            continue
        path = prices(ticket["asset"], t)
        check(
            len(path) == 721 and all(number(x) and x > 0 for x in path),
            "incomplete marks",
        )
        units = 25.0 / (path[0] * 1.0015 * 1.001)
        paid = units * path[0] * (1 + slip)
        cost = paid * 1.001
        sale = units * path[-1] * (1 - slip)
        net = sale * 0.999 - cost
        check(cost <= cash, "negative cash")
        for name, value in {
            "entry": path[0],
            "exit": path[-1],
            "units": units,
            "spent": cost,
            "gross": units * (path[-1] - path[0]),
            "fee": (paid + sale) * 0.001,
            "slip": (path[0] + path[-1]) * units * slip,
            "net": net,
        }.items():
            near(value, ticket[name])
            fields[name].append(value)
        for price in path:
            mark = cash - cost + price * units * (1 - slip) * 0.999
            peak = max(peak, mark)
            dd = max(dd, (peak - mark) * 100 / peak)
        cash += net
        weekly[week].append(net)
        wins += net > 0
    result = {k: fsum(fields[k]) for k in ("gross", "net", "fee", "slip")}
    near(result["net"], cash - 400)
    near(result["net"], result["gross"] - result["fee"] - result["slip"])
    return dict(
        **result,
        cash=cash,
        drawdown_pct=dd,
        tickets=len(fields["net"]),
        wins=wins,
        weekly={k: fsum(nums) for k, nums in weekly.items()},
    )


def verify_pair(books, rows, prices):
    """Hold quantity, symbols, clock and exit prices constant across both cost settings."""
    keys = (
        "time",
        "entry_ms",
        "exit_ms",
        "index",
        "asset",
        "units",
        "week",
        "entry",
        "exit",
    )
    signature = lambda t: tuple(t[k] for k in keys)
    check(
        [signature(t) for t in rows["base"]] == [signature(t) for t in rows["stress"]],
        "different entry, size, or exit in stress simulation",
    )
    result = {}
    for level, slip in LEVELS.items():
        r = ledger(rows[level], slip, prices)
        b = books[level]
        check(b["weekly"].keys() == r["weekly"].keys(), "week drift")
        for k, v in r.items():
            if k == "weekly":
                for week, value in v.items():
                    near(value, b[k][week])
            else:
                near(v, b[k])
        result[level] = r
    # Use the exact stored weekly tie order only after independent reconstruction.
    h = paired_weeks(books["base"]["weekly"], books["stress"]["weekly"])
    for level, week, amount in (
        ("base", "regular_week", "base_ex"),
        ("stress", "stress_week", "stress_ex"),
    ):
        b = books[level]
        check(b["best_week"] == h[week], "best-week mismatch")
        if h[amount] is None:
            check(b["without_best_week"] is None, "unearned exclusion")
        else:
            near(h[amount], b["without_best_week"])
    if h["same_week_ex"] is not None:
        recalc = ledger(
            rows["stress"], LEVELS["stress"], prices, omit=h["regular_week"]
        )
        near(h["same_week_ex"], recalc["net"])
        result["stress_same_week_drawdown_pct"] = recalc["drawdown_pct"]
    return {**result, "exclusions": h}
