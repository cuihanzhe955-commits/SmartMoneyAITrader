"""Only rank tradable alternatives. Parent admission, fees, size and exit clock stay frozen."""

from math import fsum

import numpy as np

from scripts import spot_spread_policy as original
from scripts.spot_model_store import require as check

NAMES = (*original.NAMES, "rank_only", "relay")
matured = original.matured


def utility(gross, adverse):
    """In bp, penalize adverse excursion beyond the loss already in terminal P/L. Training only."""
    g, a = map(np.asarray, (gross, adverse))
    check(
        g.ndim == 1
        and len(g) > 0
        and len(g) % 8 == 0
        and a.shape == g.shape
        and all(v.dtype.kind in "iuf" and np.isfinite(v).all() for v in (g, a)),
        "bad training outcome",
    )
    g, a = g.astype(np.float64), a.astype(np.float64)
    check(
        (g > -10000).all()
        and (a >= 0).all()
        and (a < 10000).all()
        and (a + np.minimum(0.0, g) >= -1e-7).all(),
        "inconsistent or incomplete price path",
    )
    return g - 0.25 * np.maximum(0.0, a + np.minimum(0.0, g))


def rerank(t, base_flags, allowed, ranking):
    parent, ok = map(np.asarray, (base_flags, allowed))
    flags = original.schedule(t, ok, ranking, np.ones_like(ok))
    check(
        parent.shape == flags.shape
        and parent.dtype == bool
        and not (parent & ~ok).any()
        and np.array_equal(flags.sum(1), parent.sum(1)),
        "changed parent eligibility or entry clock",
    )
    return flags


def positions(t, forecasts, v):
    selected = original.positions(t, forecasts, v)
    parent, allowed, pred, margin = selected["peer"]
    for arm, source in (("rank_only", "spread"), ("relay", "relay")):
        relative, tail = (np.asarray(v[source + "_" + k]) for k in ("relative", "tail"))
        check(
            relative.shape == tail.shape == (8 * len(t),)
            and ((tail >= 0) & (tail <= 1)).all(),
            "invalid ranking inputs",
        )
        score = (relative - 300.0 * tail).reshape(-1, 8)
        flags = rerank(t, parent, allowed, score)
        check(
            (margin[flags] > 0).all()
            and (original.tide.after_cost(pred[flags]) > 0).all(),
            "ineligible alternative",
        )
        selected[arm] = (flags, allowed, pred, margin)
    return selected


def metrics(t, paths, v, assets, start=0):
    # Original six arms and trace use exactly the signed-off implementation.
    books, log, trace = original.metrics(t, paths, v, assets, start)
    forecasts, *_ = matured(t, paths, v)
    selected = positions(t, forecasts, v)
    for i, row in enumerate(trace, start):
        for key in original.NAMES:
            check(
                np.flatnonzero(selected[key][0][i]).tolist() == row["flags"][key],
                "changed baseline",
            )
    for arm in ("rank_only", "relay"):
        flags, allowed, pred, margin = selected[arm]
        choice = flags[start:]
        parent = selected["peer"][0][start:]
        for i, row in enumerate(trace):
            row["flags"][arm] = np.flatnonzero(choice[i]).tolist()
        book = {**books["peer"], "books": {}, "changed": int((choice & ~parent).sum())}
        for level in ("base", "stress"):
            b, rows = original.clock.accounting(t[start:], paths[start:], choice, level)
            book["books"][level] = b
            reference = {
                item["time"]: item
                for item in log
                if item["arm"] == "peer" and item["level"] == level
            }
            check(
                len(reference) == len(rows) == b["tickets"], "different exposure count"
            )
            for z, (i, k) in zip(rows, np.argwhere(choice), strict=True):
                j = i + start
                prior = reference[z["time"]]
                check(
                    abs(prior["spent"] - z["spent"]) < 1e-8
                    and prior["exit_ms"] == z["exit_ms"]
                    and prior["entry_ms"] == z["entry_ms"],
                    "different risk budget or exit",
                )
                if prior["index"] == k:
                    check(abs(prior["net"] - z["net"]) < 1e-8, "price or cost drift")
                log.append(
                    {
                        **z,
                        "asset": assets[k],
                        "level": level,
                        "arm": arm,
                        "pred_bp": float(pred[j, k]),
                        "margin_bp": float(margin[j, k]),
                        "options": int(allowed[j].sum()),
                        "original_asset": prior["asset"],
                        "net_delta": z["net"] - prior["net"],
                    }
                )
            delta = fsum(
                z["net_delta"] for z in log if z["arm"] == arm and z["level"] == level
            )
            check(
                abs(delta - (b["net"] - books["peer"]["books"][level]["net"])) < 1e-8,
                "matched difference",
            )
        books[arm] = book
    return books, log, trace
