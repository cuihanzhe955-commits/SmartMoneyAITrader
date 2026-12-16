"""Only anonymous, aggregate quote errors are allowed across the desktop bridge."""

import json
import math
import os
import tempfile
from pathlib import Path

NAME = "quote-study-v1.json"
STATES = ("collecting", "complete", "interrupted")
COUNTS = ("issued", "scored", "trained", "pending", "missed", "capable", "signals", "profitable")
ERRORS = ("raw", "calibrated", "flat")


def summarize(study, start, now, phase):
    rows = study.outcomes
    signals = [r for r in rows if r["liquid"] and r["calibrated"] > r["hurdle"]]

    def error(name):
        if not rows:
            return None
        return math.fsum(abs(r["actual"] - r.get(name, 0)) for r in rows) / len(rows)

    return {
        "start": start,
        "ts": now,
        "phase": phase,
        "issued": study.counts["started"],
        "scored": len(rows),
        "trained": study.counts["updates"],
        "pending": len(study.pending),
        "missed": study.counts["missed"] + study.counts["fee_changed"],
        "capable": sum(r["net"] is not None for r in rows),
        "signals": len(signals),
        "profitable": sum(r["net"] is not None and r["net"] > 0 for r in signals),
        "raw": error("raw"),
        "calibrated": error("calibrated"),
        "flat": error("flat"),
    }


def publish(folder, values):
    # This file is advisory. A busy reader or a locked drive must never affect the desk.
    dest = folder / NAME
    if dest.is_symlink():
        raise OSError("unexpected panel path")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False, encoding="utf8") as f:
            temp = Path(f.name)
            json.dump(values, f, allow_nan=False)
        os.replace(temp, dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_panel(root, now):
    folder = Path(root).parent / "spot-demo-feedback-v1"
    path = folder / NAME
    try:
        if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)() or path.is_symlink():
            return None
        with path.open("rb") as f:
            raw = f.read(4097)
        if len(raw) > 4096:
            return None
        obj = json.loads(raw)
        result = {k: obj[k] for k in ("phase", "start", "ts") + COUNTS + ERRORS}
        if result["phase"] not in STATES or any(
            type(result[k]) is not int or not 0 <= result[k] < 2**53 for k in ("start", "ts") + COUNTS
        ):
            return None
        n = result["scored"]
        if not (
            0 < result["start"] <= result["ts"] <= now
            and n + result["pending"] + result["missed"] == result["issued"]
            and result["trained"] <= n
            and result["capable"] <= n
            and result["profitable"] <= result["signals"] <= n
            and result["profitable"] <= result["capable"]
        ):
            return None
        if n:
            if not all(
                type(result[k]) in (float, int) and math.isfinite(result[k]) and result[k] >= 0
                for k in ERRORS
            ):
                return None
        elif any(result[k] is not None for k in ERRORS):
            return None
        if result["phase"] == "complete" and (result["pending"] or not n):
            return None
        if result["phase"] == "collecting" and now - result["ts"] > 30_000:
            result["phase"] = "stale"
        return result
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None
