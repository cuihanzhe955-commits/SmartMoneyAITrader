"""A single re-evaluation with information available before the four-hour exit fill."""

from __future__ import annotations

import hashlib

import numpy as np

from scripts import spot_adapt_policy as old
from scripts import spot_swing_data as data
from scripts import spot_tide_model as cost
from scripts.spot_model_store import require as check

EARLY = 240
FINAL = 720
PARENTS = ("spread", "peer", "relay")
EXTRA = tuple(f"{k}_{m}" for k in PARENTS for m in ("four", "guard"))
NAMES = (*old.NAMES, *EXTRA)


def target(bars, idx):
    """idx is the last closed minute at the original decision, not its next-minute fill."""
    idx = data.pf._indices(bars, idx)
    check(idx[-1] + FINAL + 1 < len(bars), "incomplete hold")
    prices = np.asarray(bars, dtype=np.float64)
    buy = prices[idx + EARLY + 1]
    finish = prices[idx + FINAL + 1]
    check(
        all(np.isfinite(x).all() and (x > 0).all() for x in (buy, finish)),
        "invalid exit prices",
    )
    # Both alternatives sell once. Same proportional exit costs cancel in their ratio.
    # Undo only the legacy target encoder's simulated round trip. No extra order occurs.
    move = 1e4 * (finish / buy - 1)
    encoded = cost.before_cost(move.ravel())
    check(
        np.allclose(cost.after_cost(encoded), move.ravel(), atol=1e-8, rtol=0),
        "double cost",
    )
    return encoded


def features(bars, tape, idx, norm, origin):
    """The +240 decision precedes the fill by one minute. Verify the full batch against cut prefixes."""
    idx = data.pf._indices(bars, idx)
    at = idx + EARLY
    check(at[-1] < len(bars), "missing recheck")
    x, _ = data.features(bars, tape, at, norm, origin)
    for j in {0, len(at) // 2, len(at) - 1}:
        stop = at[j] + 1
        partial, _ = data.features(
            bars[:stop], tape[:stop], at[j : j + 1], norm, origin
        )
        check(np.array_equal(partial, x[8 * j : 8 * j + 8]), "future price in review")
    return x


def matrix(p, original):
    d = data.d
    frozen = d.plan()
    check(frozen["train_assets"] == p["train_assets"], "training asset drift")
    norm = original["norm"]
    batches = {}
    hashes = {}
    for part in ("fit", "select", "calibrate"):
        check(p[part] == frozen[part], "training phase drift")
        frames = []
        for month in p[part]:
            d.arch.ds.yield_for_desk()
            origin = d.arch.rd.start(month)
            panel = [d.development(frozen, s, month) for s in p["train_assets"]]
            bars, tape = (np.stack(c, axis=1) for c in zip(*panel, strict=True))
            idx = data.grid(bars, tape, part)
            clock = (origin + (idx + 1) * data.MINUTE).repeat(8)
            frame = features(bars, tape, idx, norm, origin), target(bars, idx), clock
            frames.append(frame)
            print("rows", part, month, len(clock), flush=True)
        batch = tuple(np.concatenate(k) for k in zip(*frames, strict=True))
        keys = [
            hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in batch
        ]
        check(
            keys[2] == original["sha256"][part][5]
            and len(batch[0])
            == len(batch[1])
            == len(batch[2])
            == original["rows"][part],
            "unaligned parent labels",
        )
        batches[part] = batch
        hashes[part] = keys
    for part, following in (
        ("fit", "select"),
        ("select", "calibrate"),
        ("calibrate", None),
    ):
        first = (
            batches[following][2][0] if following else d.arch.rd.start(p["months"][0])
        )
        check(
            batches[part][2][-1] + (FINAL + 1) * data.MINUTE < first,
            "label crosses split",
        )
    return batches, {
        "sha256": hashes,
        "rows": original["rows"],
        "norm": norm,
        "decision_offset": EARLY,
        "horizon": FINAL - EARLY,
        "source_clocks": {k: v[2] for k, v in hashes.items()},
    }


def durations(mask, member_scores):
    """Only the selected asset votes. Ties or insufficient negative votes keep the planned exit."""
    mask, raw = map(np.asarray, (mask, member_scores))
    check(
        mask.ndim == 2
        and mask.shape[1] == 8
        and mask.dtype == bool
        and (mask.sum(1) <= 1).all()
        and not mask[:, [2, 4]].any(),
        "invalid allocation",
    )
    check(
        raw.shape == (3, len(mask), 8)
        and raw.dtype.kind in "iuf"
        and np.isfinite(raw).all(),
        "invalid continuation scores",
    )
    negative = np.count_nonzero((raw < 0) & mask[None, :, :], axis=(0, 2))
    return np.where(negative >= 2, EARLY, FINAL).astype(np.int64), negative
