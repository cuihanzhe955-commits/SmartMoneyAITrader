"""Close a time-bounded observation after the original eligibility window, without backfill."""

from __future__ import annotations

import json

from scripts import (
    spot_shadow_data as ds,
    spot_shadow_gpu_compare as pilot,
    spot_shadow_reconcile as supplement,
)
from scripts.spot_shadow_gpu_pilot import ROOT as PILOT_ROOT


def closed_result(first, current, count_field):
    """Later public rows can only increase the number never witnessed by stopped observers."""
    ds.check(count_field in {"unobserved", "unseen"}, "invalid counter")
    ds.check(
        first["complete"] is current["complete"] is False
        and first["eligibility"] == current["eligibility"] == "DO_NOT_PROMOTE",
        "incomplete observation only",
    )
    before = first["audit"]
    after = current["audit"]
    tail = before.get("end") or before.get("tail")
    ds.check(tail and tail["reason"] == "desk_unconfirmed", "unexpected observer state")
    ds.check(
        all(
            type(x[k]) is int and 0 <= x[k] <= x["eligible"]
            for x in (before, after)
            for k in ("eligible", count_field)
        )
        and 0
        <= after[count_field] - before[count_field]
        == after["eligible"] - before["eligible"],
        "unexplained new data",
    )
    allowed = dict(
        before, eligible=after["eligible"], **{count_field: after[count_field]}
    )
    ds.check(
        ds.encode(dict(first, audit=allowed)) == ds.encode(current),
        "changed observation after closure",
    )
    return current


def close():
    plan = ds.plan()
    ds.check(
        ds.ms() >= plan["future_before"] + ds.MINUTE, "eligibility window remains open"
    )
    root = ds.ROOT
    values = []
    for src, dest, method, key in [
        (
            root / "supplement.json",
            root / "supplement-closed.json",
            supplement.score,
            "unobserved",
        ),
        (PILOT_ROOT / "report.json", PILOT_ROOT / "closed.json", pilot.score, "unseen"),
    ]:
        original = json.loads(src.read_bytes())
        final = closed_result(original, method(), key)
        values.append((dest, final))
    for dest, result in values:
        if dest.exists():
            ds.check(ds.encode(result) == dest.read_bytes(), "existing closure differs")
        else:
            ds.save(dest, result)
        print(dest.name, ds.digest(dest), result["audit"]["eligible"])


if __name__ == "__main__":
    close()
