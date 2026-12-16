"""Check the weekly paper study once. Only a due, explicitly enabled cycle can record evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from scripts import audit_weekly_forward as independent
from scripts import observe_weekly_spot as observer
from scripts.audit_weekly_spot import DAY, offline_guard, require

# The original pilot manifest already pins the rule, training, observer and collector files.
# These additional anchors cover their helper modules and the later independent audit.
HELPERS = {
    "audit_weekly_forward.py": "8a67a40ab37616c04876d8b99c549bf5252e0f980b8283db733458f9ef1e7691",
    "fetch_dated_basis_archives.py": "be97721e6bb55fdfc287fdfada71d3cf85f3359ff7ccd57159d708c57b12b72e",
    "research_meme_modes.py": "a26d2e7293ae47b1b1b481fa437c8b26ddd4627c8d237124779ccce29bee36d8",
    "research_daily_paper.py": "e7bb72536dbf058e4c622521f055f404dd34487c99c3d230187961998dcf51c1",
}
DUE = {"DUE", "AWAITING_FINAL"}


def check_sources():
    for name, expected in HELPERS.items():
        require(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == expected,
                f"helper changed: {name}")


@contextmanager
def exclusive(folder):
    """An OS-held lock survives neither process death nor close. Never delete a competing lock."""
    with (folder / ".cycle.lock").open("a+b") as fd:
        if not fd.tell():
            fd.write(b"0")
            fd.flush()
        fd.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_inputs(root, plan, cutoff):
    """Compare both parsers before publishing any new decision, including the initial warm-up."""
    market = root / "forward" / "market"
    tape, receipts = observer.read_daily(market, plan, cutoff)
    first, _ = observer.limits(plan)
    start = first - (max(plan["lookback_days"]) + plan["lag_days"] + 1) * DAY
    clock = observer.now()
    require(cutoff <= clock.date(), "unclosed candle")
    for i in range((cutoff - start).days):
        opening = start + i * DAY
        for symbol in plan["assets"]:
            candle, received, proof = independent.daily_evidence(market, symbol, opening, clock, {})
            closed = opening + DAY
            row = tape[symbol][closed]
            name = f"{symbol}-1d-{opening}.zip"
            require((row.close, row.high, row.low, row.quote) == candle and
                    receipts[name] == (closed, received, proof), f"parser disagreement: {name}")
    return len(receipts)


def audit_now(root):
    check_sources()
    return independent.inspect(root)


def cycle(root, *, observe=False):
    before = audit_now(root)
    if not observe or before["status"] not in DUE:
        if before["status"] == "WAITING":
            plan, _ = observer.approved(root)
            cutoff = date.fromisoformat(before["next_utc"]) - plan["lag_days"] * DAY
            require(check_inputs(root, plan, cutoff) == before["archives"], "warm-up count")
        return before

    with exclusive(root / "forward"):
        state = audit_now(root)
        if state["status"] not in DUE:
            return state  # A concurrent instance completed the observation.
        require(state == before, "different evidence after acquiring lock")
        plan, _ = observer.approved(root)
        first, end = observer.limits(plan)
        closing = state["status"] == "AWAITING_FINAL"
        day = date.fromisoformat(state["next_utc"])
        cutoff = end if closing else day - plan["lag_days"] * DAY
        start = first - (max(plan["lookback_days"]) + plan["lag_days"] + 1) * DAY
        if not closing:
            require(observer.now().date() == day, "observation deadline passed")
        else:
            require(observer.now().date() >= end and day == end, "premature finalization")
        observer.fetch(root / "forward" / "market", plan["assets"], start, cutoff - DAY)
        count = check_inputs(root, plan, cutoff)
        require(state == audit_now(root), "changed evidence while checking archives")
        # No network or date override during the actual fill/decision operation.
        written = observer.run(root, download=False)
        after = audit_now(root)
        require(after["archives"] == count, "recorded feed length")
        if closing:
            require(written["status"] == "SCORED" and after["status"] == "VERIFIED" and
                    written["primary_passed"] is after["primary_passed"] and
                    written["model_increment"] is after["model_increment"], "different final results")
        else:
            require(after["status"] == written["status"] == "OBSERVING" and
                    after["observed"] == written["recorded"] == state["observed"] + 1 and
                    after["chain"] != state["chain"] and after["primary_passed"] is None,
                    "observation was not independently confirmed")
        return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe", action="store_true",
                        help="On a due date only: verify historical files and record one paper observation.")
    args = parser.parse_args()
    if not args.observe:
        sys.addaudithook(offline_guard)
    result = cycle(independent.ROOT, observe=args.observe)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
