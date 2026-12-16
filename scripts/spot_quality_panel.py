"""Identical 12h control forecasts on normal months and withheld month-start windows."""

from __future__ import annotations

import numpy as np

from scripts import spot_quality_clock as grid
from scripts import spot_relay_eval as parent
from scripts.spot_model_store import require as check


def inputs(torch, net, extra, bars, tape, ix, start):
    check(
        bars.ndim == 2
        and bars.shape[1] == 8
        and tape.shape == (*bars.shape, 3)
        and (bars > 0).all()
        and np.isfinite(bars).all()
        and np.isfinite(tape).all()
        and ix[0] > 4320
        and ix[-1] + 720 < len(bars),
        "incomplete panel",
    )

    def forward(b, x, j):
        a = parent.forward(torch, net, b, x, j, start)
        features, _ = parent.old.data.features(b, x, j, net[-1], start)
        new = extra(features)
        check(
            not set(a).intersection(new)
            and new
            and all(
                key.startswith("quality_")
                and out.shape == (8 * len(j),)
                and np.isfinite(out).all()
                for key, out in new.items()
            ),
            "bad or overwritten control fields",
        )
        return a | new

    pred = forward(bars, tape, ix - 1)
    # Explicit cutoff on every supplemental decision, and 3 causality probes per normal month.
    indices = (
        range(len(ix))
        if len(ix) == grid.SLOTS
        else sorted({0, len(ix) // 2, len(ix) - 1})
    )
    for i in indices:
        trial = forward(bars[: ix[i]], tape[: ix[i]], ix[i : i + 1] - 1)
        parent.old.old.old.control._compare(
            trial, {k: z[i * 8 : i * 8 + 8] for k, z in pred.items()}, "prefix"
        )
    t = start + ix * grid.MINUTE
    pred.update(
        timestamp=t.repeat(8), swing_truth=parent.old.data.labels(bars, ix - 1)[0]
    )
    paths = bars[ix[:, None] + np.arange(721)]
    return t, paths, pred


def load(p, archive, torch, net, extra):
    files = archive.inventory(p)
    ordinary = []
    additional = []
    previous = None

    def take(a, b, c, idx, origin):
        q = inputs(torch, net, extra, a, b, idx, origin)
        reference = c[idx[:, None] + np.arange(721)]
        check(np.array_equal(q[1], reference), "second reader disagrees")
        return q, (origin + idx * grid.MINUTE, reference)

    for month in p["months"]:
        bars, tape = archive.read(p, files, month)
        independent = archive.independent_closes(p, files, month)
        check(np.array_equal(independent, bars), "archive close mismatch")
        start, ix = parent.offsets(p, month, len(bars))
        check(
            np.array_equal(ix - 1, parent.old.data.grid(bars, tape, "cross")),
            "month alignment",
        )
        batch = take(bars, tape, independent, ix, start)
        if previous is not None:
            left, old, prev_end = previous
            joint = [
                grid.bridge(a, b, left, start)
                for a, b in zip(old, (bars, tape, independent), strict=True)
            ]
            origin = joint[0][1]
            check(all(k == origin for _, k in joint), "history origin mismatch")
            indices = grid.boundaries(origin, prev_end, int(batch[0][0][0]))
            additional.append(take(*(panel for panel, _ in joint), indices, origin))
        ordinary.append(batch)
        previous = start, (bars, tape, independent), int(batch[0][0][-1])
        print("checked", month, len(ix), len(additional), flush=True)
    check(len(ordinary) == 14 and len(additional) == 13, "missing frozen months")

    def join(groups):
        main = parent.combine([g[0] for g in groups])
        ref = tuple(
            np.concatenate(col) for col in zip(*(g[1] for g in groups), strict=True)
        )
        return main, ref

    primary = join(ordinary)
    supplement = join(additional)
    a, b = primary[0][0], supplement[0][0]
    check((len(a), len(b)) == (2248, 208), "clock size mismatch")
    grid.disconnected(a, b)
    return primary, supplement


def merge_for_history(primary, supplement):
    # At a month-start decision, earlier realized outcomes may debit the
    # forecaster. Never pool the two performance series or include a future outcome.
    (a, ref_a), (b, ref_b) = primary, supplement
    grid.disconnected(a[0], b[0])
    check(set(a[2]) == set(b[2]), "forecast schema changed")
    order = np.argsort(np.r_[a[0], b[0]])

    def merge(x, y):
        return np.concatenate((x, y))[order]

    v = {k: merge(a[2][k].reshape(-1, 8), b[2][k].reshape(-1, 8)).ravel() for k in a[2]}
    bundle = (merge(a[0], b[0]), merge(a[1], b[1]), v)
    reference = (merge(ref_a[0], ref_b[0]), merge(ref_a[1], ref_b[1]))
    mask = order >= len(a[0])
    check(
        np.array_equal(bundle[0][mask], b[0])
        and np.array_equal(bundle[0].repeat(8), v["timestamp"]),
        "bad supplement clock",
    )
    return bundle, reference, mask
