"""Pre-registered spot controls. Scoring and delayed feedback never mutate training state."""

import numpy as np

from scripts import spot_anchor_feedback as feedback
from scripts import spot_anchor_model as model
from scripts import spot_swing_economics as economics
from scripts import spot_swing_ledger as ledger
from scripts import spot_swing_model as old
from scripts import spot_tail_comparison as short
from scripts.spot_model_store import require as check

ARMS = ("static", "adaptive")
SAFETY = (
    "eligible",
    "role_unfamiliar",
    "role_mixed",
    "tail_loss",
    "tail_excess",
    "tail_extreme",
    "fresh_extreme",
    "payoff_extreme",
    "swing_loss",
    "swing_excess",
    "swing_extreme",
)
TARGETS = (0, 1, 3, 5, 6, 7)


def history_check(stamps, forecasts, paths):
    """Compare queue against a separate direct window sum, and cut off all unobserved prices."""
    correction, n = feedback.correction(stamps, forecasts, paths[:, 0], paths[:, -1])
    for i, now in enumerate(stamps):
        anchor = np.isin(stamps // 3600000 % 24, [4, 16])
        available = (
            (stamps >= now - 28 * 86400000) & (stamps + 721 * 60000 <= now) & anchor
        )
        ix = np.flatnonzero(available)
        y = 1e4 * (paths[ix, -1][:, TARGETS] / paths[ix, 0][:, TARGETS] - 1)
        locked = np.clip((forecasts[ix][:, TARGETS] - y).mean(1), -300, 300)
        expected = float(np.clip(locked.sum() / (len(ix) + 14), 0, 100))
        check(
            n[i] == len(ix) and abs(correction[i] - expected) < 1e-8,
            "non-causal or incorrect bias debit",
        )
    for j in sorted({0, len(stamps) // 2, len(stamps) - 1}):
        end = paths[: j + 1, -1].copy()
        end[stamps[: j + 1] + 721 * 60000 > stamps[j]] = np.nan
        prefix, counts = feedback.correction(
            stamps[: j + 1], forecasts[: j + 1], paths[: j + 1, 0], end
        )
        check(
            np.array_equal(prefix, correction[: j + 1])
            and np.array_equal(counts, n[: j + 1]),
            "future-dependent correction",
        )
    return correction, n


def select(v, pred, stamps):
    # Explicit allowlist: decision code receives no outcomes or future trade information.
    guards = {key: v[key] for key in SAFETY}
    raw = {k: v["anchor_" + k] for k in ("loss", "extreme", "excess")}
    pick, net, margin = model.rank(guards, {**raw, "pred": pred})
    buy = 1.0015 * 1.001
    sell = 0.9985 * 0.999
    expected = (sell * (1e4 + pred) - 1e4 * buy) / buy
    cost = 12.5 * np.maximum.reduce((raw["loss"], v["swing_loss"], v["tail_loss"]))
    cost += 0.05 * np.maximum.reduce(
        (raw["excess"], v["swing_excess"], v["tail_excess"])
    )
    check(
        np.allclose(net, expected, atol=1e-8, rtol=0)
        and np.allclose(margin, expected - cost, atol=1e-8, rtol=0),
        "cost mismatch",
    )
    safe = v["eligible"] & ~v["role_unfamiliar"]
    for key in (
        "role_mixed",
        "tail_extreme",
        "fresh_extreme",
        "payoff_extreme",
        "swing_extreme",
        "anchor_extreme",
    ):
        safe &= v[key] < 0.25
    scores = np.where(safe, margin, -np.inf).reshape(-1, 8)
    independent = np.zeros_like(scores, dtype=bool)
    for i, row in enumerate(scores):
        if row.max() > 0:
            independent[i, int(row.argmax())] = True
    check(np.array_equal(pick, independent.ravel()), "risk or price mask disagrees")
    chosen = old.schedule(stamps, pick)
    slots = np.flatnonzero(independent.any(1))
    kept = []
    for i in slots:
        if not kept or stamps[i] - stamps[kept[-1]] >= 720 * 60000:
            kept.append(i)
    check(
        np.array_equal(np.flatnonzero(chosen.any(1)), kept)
        and np.array_equal(chosen[kept], independent[kept]),
        "position overlap",
    )
    return pick, net, margin, chosen, safe


def measure(stamps, paths, v, offset, assets, prior):
    pred = v["anchor_pred"] - offset.repeat(8)
    pick, net, margin, chosen, safe = select(v, pred, stamps)
    view = {
        **v,
        **{
            "swing_" + k: v["anchor_" + k]
            for k in ("bear", "neutral", "bull", "extreme")
        },
        "swing_pred": pred,
        "swing_pick": pick,
        "swing_net": net,
        "swing_margin": margin,
    }
    quality = economics.metrics(view, prior, stamps)
    quality["safe_margin"] = int((safe & (margin > 0)).sum())
    quality["raw_price_bias"] = float(
        (v["anchor_pred"] - v["swing_truth"])[v["eligible"]].mean()
    )
    quality["average_debit_bp"] = float(offset.mean())
    quality["price_up_share"] = float((pred[v["eligible"]] > 0).mean())
    quality["actual_up_share"] = float((v["swing_truth"][v["eligible"]] > 0).mean())
    check(quality["traded"] == int(chosen.sum()), "trade count mismatch")
    books = {}
    journal = []
    for level, slip in economics.LEVELS.items():
        book, tickets = ledger.settle(stamps, paths, chosen, slip)
        economics.audit_cash(stamps, paths, chosen, slip, book, tickets)
        basket = ledger.basket(stamps, paths, chosen, slip)
        same, _ = short.ledger(stamps, paths[:, :241], chosen, slip)
        asset_net = {}
        for row, (i, k) in zip(tickets, np.argwhere(chosen), strict=True):
            sym = assets[k]
            a = i * 8 + k
            asset_net[sym] = asset_net.get(sym, 0.0) + row["net"]
            journal.append(
                {
                    **row,
                    "level": level,
                    "asset": sym,
                    "pred_bp": float(pred[a]),
                    "basket_prediction_bp": float(v["anchor_common"][a]),
                    "relative_bp": float(v["anchor_alpha"][a]),
                    "bias_debit_bp": float(offset[i]),
                    "margin_bp": float(margin[a]),
                    "actual_bp": float(v["swing_truth"][a]),
                    "adverse_bp": float(v["swing_adverse"][a]),
                }
            )
        check(abs(sum(asset_net.values()) - book["net"]) < 1e-7, "asset total mismatch")
        books[level] = {
            "book": book,
            "basket": basket,
            "same_entry_4h": same,
            "assets": asset_net,
            "without_best_asset": book["net"] - max(asset_net.values())
            if len(asset_net) > 1
            else None,
        }
    return {"metrics": quality, "books": books}, journal


def verdict(old_result, monthly, new):
    """Apply all original economic gates, then compare both new arms without winner selection."""
    current = new["adaptive"]
    total = current["books"]
    base = old_result["long"]
    long = {
        **base,
        "prior_swing": base["swing"],
        "swing": total,
        "static": new["static"]["books"],
    }
    parts = {
        m: {
            "coverage": old_result["monthly"][m]["coverage"],
            "long": {"swing": record["adaptive"]["books"]},
            "metrics": record["adaptive"]["metrics"],
        }
        for m, record in monthly.items()
    }
    metric = current["metrics"]
    result = economics.verdict("cross", parts, long, old_result["short"], metric)
    fails = result["failures"]
    ref = old_result["metrics"]
    if metric["mae"] >= ref["mae"]:
        fails.append("prior_mae")

    def selected_bias(q):
        return (
            abs(q["chosen_forecast_bp"] - q["chosen_real_bp"]) if q["traded"] else None
        )

    if (
        not metric["traded"]
        or not ref["traded"]
        or selected_bias(metric) >= selected_bias(ref)
    ):
        fails.append("selection_bias")
    if (
        metric["risk"]["brier"] > ref["risk"]["brier"]
        or metric["risk"]["caught"] < ref["risk"]["caught"]
    ):
        fails.append("prior_risk")
    for level, entries in total.items():
        prev = base["swing"][level]["book"]["mean"]
        avg = entries["book"]["mean"]
        if avg is None or prev is None or avg <= prev:
            fails.append(level + ":per_trade")
        if (entries["without_best_asset"] or 0) <= 0:
            fails.append(level + ":asset_concentration")
    result["failures"] = sorted(fails)
    result["passed"] = not fails
    return result
