"""Passive time-of-visibility probe. Only anonymous rows of the public tape near pending label cutoffs."""

from __future__ import annotations

import json
import os
import time

from scripts import spot_shadow_data as ds, spot_shadow_watch as watch


def record(p, cfg, dest):
    now = ds.ms()
    step = cfg["block_minutes"]
    end = p["future_before"]
    cuts = []
    for slot in range(p["future_from"] // ds.MINUTE, end // ds.MINUTE, step):
        boundary = slot * ds.MINUTE + cfg["finalize_ms"]
        if now < boundary - 2500 and boundary + 5000 < end:
            cuts.append((slot, boundary))
    ds.check(cuts and dest.parent == ds.ROOT and not dest.is_symlink(), "no remaining observation")
    mono = time.monotonic_ns()
    with dest.open("xb") as f:
        for slot, t in cuts:
            remaining = (t - 2500 - ds.ms()) / 1000
            if remaining > 0:
                time.sleep(remaining)
            status = json.loads((ds.TAPE.parent / "status.json").read_bytes())
            ds.check(watch.alive(status, ds.ms(), p), "background state")
            seen = set()
            while ds.ms() < t + 5000:
                start = ds.ms()
                ds.check(abs(start - now - (time.monotonic_ns() - mono) / 1e6) < 1000, "clock jump")
                grouped = watch.matured(slot, t)
                finished = ds.ms()
                observations = sorted((sym, at) for sym, _, at in grouped)
                ds.check(set(observations) >= seen, "non-monotonic label visibility")
                seen = set(observations)
                f.write(
                    ds.encode(
                        dict(
                            slot=slot, boundary=t, requested=start, returned=finished, available=observations
                        )
                    )
                    + b"\n"
                )
                f.flush()
                time.sleep(0.20)
            os.fsync(f.fileno())
            print("observed public label times", slot, len(seen), flush=True)


if __name__ == "__main__":
    p = ds.plan()
    record(p, watch.secondary(p), ds.ROOT / "visibility.jsonl")
