"""Check aggregate arithmetic only. No network, model, account or local runtime needed."""

from datetime import date, timedelta
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path

EXPECTED = "5249f93a7d0945066cee3afba67e33f3e9fcaaa3708b3a288cc103e102eec471"
ARMS = {"spread", "choice", "factor", "conditional", "residual_guard", "focusnet"}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def match(left, right):
    if left is None or right is None:
        check(left is right, "missing exclusion result")
    else:
        check(isclose(left, right, rel_tol=0, abs_tol=1e-8), (left, right))


def check_arm(arm):
    a, s, x = arm["base"], arm["stress"], arm["excluding"]
    check(a["tickets"] == s["tickets"] == arm["errors_bp"]["own_entries"]["count"],
          "trade counts differ")
    check(a["weekly"].keys() == s["weekly"].keys(), "stress trade weeks differ")
    for book in (a, s):
        match(book["net"], book["gross"] - book["fee"] - book["slip"])
        match(book["net"], fsum(book["weekly"].values()))
    match(a["gross"], s["gross"])
    match(a["slip"] * 2, s["slip"])
    w = a["weekly"]
    if len(w) < 2:
        check(all(t is None for t in x.values()), "not enough weeks")
    else:
        best = max(w, key=w.get)
        match(x["base_ex"], a["net"] - w[best])
        match(x["same_week_ex"], s["net"] - s["weekly"][best])
        match(x["stress_ex"], s["net"] - max(s["weekly"].values()))


def remove_four(book):
    # UTC entry weeks touched by 2025-10-01 through 2026-11-30, including idle weeks.
    start = date(2025, 10, 1)
    monday = start - timedelta(days=start.weekday())
    values = []
    while monday <= date(2026, 11, 30):
        y, w, _ = monday.isocalendar()
        values.append(book["weekly"].get(f"{y}-W{w:02}", 0.0))
        monday += timedelta(weeks=1)
    match(fsum(values), book["net"])
    remaining = [fsum(values[:i] + values[i + 4:]) for i in range(len(values) - 3)]
    check(len(remaining) == 59, "wrong calendar")
    return sum(t > 0 for t in remaining), min(remaining), max(remaining)


def main():
    raw = Path(__file__).with_name("focusnet_summary.json").read_bytes()
    raw = raw.replace(b"\r\n", b"\n")
    check(sha256(raw).hexdigest() == EXPECTED, "unexpected summary digest")
    samples = json.loads(raw)["samples"]
    check(set(samples) == {"A-result", "B-result", "A-boundary", "B-boundary"},
          "missing sample")
    for name, report in sorted(samples.items()):
        primary = name.endswith("-result")
        check(report["decisions"] == (2248 if primary else 208), "wrong decision grid")
        check(set(report["arms"]) == ARMS, "wrong models")
        for result in report["arms"].values():
            check_arm(result)
        if primary:
            focus = report["arms"]["focusnet"]
            for cost in ("base", "stress"):
                n, low, high = remove_four(focus[cost])
                print(f"{name} {cost} excluding four weeks: {n}/59 positive, "
                      f"range [{low:.4f}, {high:.4f}] USDT")
            # Fixed quantities make net proceeds affine in the symmetric slip rate.
            base, stress = focus["base"]["net"], focus["stress"]["net"]
            at_zero = 2 * base - stress
            match(at_zero, focus["base"]["gross"] - focus["base"]["slip"] / 1.5)
            limit = 15 * at_zero / (base - stress)
            print(f"{name} zero-slip net: {at_zero:.4f} USDT, break-even slip "
                  + (f"{limit:.2f} bp" if limit >= 0 else "not feasible"))
    print("OK: 24 aggregate books, both cost levels. Minute replay not included.")


if __name__ == "__main__":
    main()
