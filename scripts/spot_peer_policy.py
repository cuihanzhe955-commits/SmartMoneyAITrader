"""Matched-time peer attribution. Rankers cannot add a trade, increase size or clear a risk veto."""

from collections import defaultdict
from math import fsum

import numpy as np

from scripts import spot_anchor_policy as anchor
from scripts import spot_peer_selection as selection
from scripts import spot_swing_economics as econ
from scripts import spot_swing_ledger as ledger
from scripts.spot_model_store import require as check


def permitted(v, stamps, discount):
    # Only scheduled rows. Masking happens before ranking, with no realized values as inputs.
    pred = v["anchor_pred"] - discount.repeat(8)
    _, _, margin, original, safe = anchor.select(v, pred, stamps)
    eligible = (safe & (margin > 0)).reshape(-1, 8)
    rank = v["peer_rank"].reshape(-1, 8)
    flags = selection.choose(original, eligible, rank)
    check(np.array_equal(flags.any(1), original.any(1)), "changed decision clock")
    for j in np.flatnonzero(original.any(1)):
        old = int(original[j].argmax())
        winner = max(
            np.flatnonzero(eligible[j]), key=lambda k: (rank[j, k], k == old, -k)
        )
        check(flags[j, winner] and flags[j].sum() == 1, "inconsistent peer choice")
    return pred, margin, original, flags, eligible


def measure(t, paths, v, discount, assets, reference):
    pred, margin, source, flags, eligible = permitted(v, t, discount)
    ix = flags.ravel()
    check(int(ix.sum()) == reference["metrics"]["traded"], "changed reference count")
    # Price/risk forecasts are deliberately identical to adaptive. Only selected-row metrics change.
    quality = {
        **reference["metrics"],
        "chosen_forecast_bp": float(pred[ix].mean()) if ix.any() else None,
        "chosen_real_bp": float(v["swing_truth"][ix].mean()) if ix.any() else None,
        "chosen_deep": int((v["swing_adverse"][ix] >= 300 - 1e-9).sum()),
        "changed": int((flags & ~source).sum()),
        "multi": int(((eligible.sum(1) > 1) & flags.any(1)).sum()),
    }
    books, journal = {}, []
    for level, slip in econ.LEVELS.items():
        book, rows = ledger.settle(t, paths, flags, slip)
        econ.audit_cash(t, paths, flags, slip, book, rows)
        basket = ledger.basket(t, paths, flags, slip)
        check(
            basket == reference["books"][level]["basket"], "different benchmark clock"
        )
        earlier, _ = anchor.short.ledger(t, paths[:, :241], flags, slip)
        by_asset = defaultdict(float)
        for ticket, (j, k) in zip(rows, np.argwhere(flags), strict=True):
            pos = j * 8 + k
            check(
                ticket["time"] == t[j] and ticket["index"] == k and margin[pos] > 0,
                "ticket drift",
            )
            by_asset[assets[k]] += ticket["net"]
            journal.append(
                {
                    **ticket,
                    "asset": assets[k],
                    "level": level,
                    "original": assets[source[j].argmax()],
                    "options": int(eligible[j].sum()),
                    "allowed": [assets[q] for q in np.flatnonzero(eligible[j])],
                    "pred_bp": float(pred[pos]),
                    "margin_bp": float(margin[pos]),
                    "rank": float(v["peer_rank"][pos]),
                    "actual_bp": float(v["swing_truth"][pos]),
                }
            )
        check(abs(book["net"] - fsum(by_asset.values())) < 1e-7, "asset book mismatch")
        books[level] = {
            "book": book,
            "basket": basket,
            "same_entry_4h": earlier,
            "assets": dict(by_asset),
            "without_best_asset": book["net"] - max(by_asset.values())
            if len(by_asset) > 1
            else None,
        }
    return {"metrics": quality, "books": books}, journal


def paired(source, peer, level):
    old = [r for r in source if r["arm"] == "adaptive" and r["level"] == level]
    new = [r for r in peer if r["level"] == level]
    weeks = defaultdict(list)
    changed = 0
    for a, b in zip(old, new, strict=True):
        check(
            all(a[k] == b[k] for k in ("time", "entry_ms", "exit_ms", "week"))
            and a["asset"] == b["original"]
            and abs(a["spent"] - b["spent"]) < 1e-8,
            "mismatched control or exposure",
        )
        delta = b["net"] - a["net"]
        if a["asset"] == b["asset"]:
            check(abs(delta) < 1e-10, "same symbol different cash")
        else:
            check(b["options"] >= 2, "changed a forced trade")
            changed += 1
        weeks[b["week"]].append(delta)
    weekly = {k: fsum(vals) for k, vals in weeks.items()}
    total = fsum(weekly.values())
    best = max(sorted(weekly), key=weekly.get, default=None)
    return {
        "weeks": len(weekly),
        "changed": changed,
        "net_gain": total,
        "weekly": weekly,
        "strongest_week": best,
        "gain_without_strongest_week": total - weekly[best]
        if len(weekly) > 1
        else None,
    }


def verdict(result, matching):
    arms = result["challengers"]
    peer = arms["peer"]
    # Apply all pre-existing financial gates to the peer book using unchanged forecasts.
    monthly = {u: {"adaptive": m["peer"]} for u, m in result["monthly"].items()}
    verdict = anchor.verdict(
        result["baseline"], monthly, {"adaptive": peer, "static": arms["static"]}
    )
    issues = verdict["failures"]
    if peer["metrics"]["multi"] < 30:
        issues.append("peer:multi_option_count")
    for level, comp in matching.items():
        diff = (
            peer["books"][level]["book"]["net"]
            - arms["adaptive"]["books"][level]["book"]["net"]
        )
        check(
            abs(diff - comp["net_gain"]) < 1e-7
            and comp["changed"] == peer["metrics"]["changed"],
            "gain drift",
        )
        if comp["weeks"] < 12 or not comp["changed"]:
            issues.append(level + ":peer_sample")
        if diff <= 0 or (comp["gain_without_strongest_week"] or 0) <= 0:
            issues.append(level + ":selection_gain")
    verdict["failures"] = sorted(issues)
    verdict["passed"] = not issues
    return verdict
