"""Economic checks for the predeclared 12h horizon. No account, credentials or trading."""

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_payoff_ledger as payoff
from scripts import spot_severity_assess as assess
from scripts import spot_severity_ledger as short
from scripts import spot_swing_ledger as ledger
from scripts import spot_swing_model as model
from scripts import spot_tail_comparison as legacy
from scripts.spot_model_store import require as check

LEVELS = {"base": 0.0015, "stress": 0.003}
LONG = ("roles_memory_12h", "joint_12h", "payoff_12h", "swing")


def decisions(v, stamps):
    result = {}
    for a in LONG:
        source = "swing_pick" if a == "swing" else a.removesuffix("_12h") + "_flag"
        result[a] = model.schedule(stamps, v[source])
    return result


def audit_mask(v, stamps, paths):
    """Independently reconstruct the pre-cost returns, guard waterfall and occupancy."""
    check(
        np.array_equal(stamps.repeat(8), v["timestamp"])
        and paths.shape == (len(stamps), 721, 8),
        "wrong timestamp or price tape",
    )
    gross = 1e4 * (paths[:, -1] / paths[:, 0] - 1)
    adverse = 1e4 * (1 - paths.min(1) / paths[:, 0])
    check(
        np.allclose(gross.ravel(), v["swing_truth"], atol=1e-8, rtol=0)
        and np.allclose(adverse.ravel(), v["swing_adverse"], atol=1e-8, rtol=0),
        "swing truth mismatch",
    )
    short._masks(v, stamps, paths[:, :241])
    payoff._payoff_mask(v, (len(stamps), 8))
    # Recover the 12h risk penalty without using the inference module's scoring function.
    sell = (1 - 0.0015) * (1 - 0.001)
    buy = (1 + 0.0015) * (1 + 0.001)
    expected = (v["swing_pred"] * sell + 1e4 * (sell - buy)) / buy
    margin = (
        expected
        - 12.5 * np.maximum(v["tail_loss"], v["swing_loss"])
        - 0.05 * np.maximum(v["tail_excess"], v["swing_excess"])
    )
    check(
        np.allclose(expected, v["swing_net"], atol=1e-8, rtol=0)
        and np.allclose(margin, v["swing_margin"], atol=1e-8, rtol=0),
        "swing margin drift",
    )
    safe = v["eligible"] & ~v["role_unfamiliar"]
    for key in (
        "role_mixed",
        "tail_extreme",
        "payoff_extreme",
        "fresh_extreme",
        "swing_extreme",
    ):
        check(
            np.isfinite(v[key]).all() and ((v[key] >= 0) & (v[key] <= 1)).all(),
            "invalid risk probability",
        )
        safe &= v[key] < 0.25
    candidate = np.where(safe, margin, -np.inf).reshape(-1, 8)
    chosen = np.zeros_like(candidate, dtype=bool)
    for j, row in enumerate(candidate):
        best = int(row.argmax())
        if row[best] > 0:
            chosen[j, best] = True
    check(np.array_equal(chosen.ravel(), v["swing_pick"]), "bad candidate ranking")
    masks = decisions(v, stamps)
    for a in LONG:
        raw = (
            chosen
            if a == "swing"
            else v[a.removesuffix("_12h") + "_flag"].reshape(-1, 8)
        )
        active = np.flatnonzero(raw.any(1))
        rebuilt = np.zeros_like(raw)
        while len(active):
            j = active[0]
            rebuilt[j] = raw[j]
            active = active[stamps[active] >= int(stamps[j]) + 43200000]
        check(np.array_equal(rebuilt, masks[a]), "holding schedule drift")
    return masks


def audit_cash(stamps, paths, chosen, slip, book, tickets):
    """Second arithmetic path using normalized net returns and a price-relative NAV."""
    positions = np.argwhere(chosen)
    check(
        len(positions) == len(tickets) == book["tickets"], "missing or duplicate trade"
    )
    curve = [np.array([400.0])]
    for (j, k), ticket in zip(positions, tickets, strict=True):
        t = int(stamps[j])
        path = paths[j, :, k]
        check(
            (t, t + 60000, t + 721 * 60000, int(k))
            == (ticket["time"], ticket["entry_ms"], ticket["exit_ms"], ticket["index"])
            and path[0] == ticket["entry"]
            and path[-1] == ticket["exit"],
            "ticket path mismatch",
        )
        pnl = tr.after_cost(10000 * (path / path[0] - 1), slip) / 400
        check(
            abs(float(pnl[-1]) - ticket["net"]) < 1e-8
            and abs(ticket["units"] * path[0] * 1.0015 * 1.001 - 25) < 1e-8,
            "ticket cash differs",
        )
        curve.append(curve[-1][-1] + pnl)
    equity = np.concatenate(curve)
    drawdown = np.max(1 - equity / np.maximum.accumulate(equity)) * 100
    check(
        abs(drawdown - book["drawdown_pct"]) < 1e-7
        and abs(equity[-1] - book["cash"]) < 1e-7,
        "marked NAV drift",
    )


def long_books(stamps, paths, v, assets):
    masks = audit_mask(v, stamps, paths)
    output = {}
    trades = []
    for a, chosen in masks.items():
        data = {}
        for level, slip in LEVELS.items():
            book, rows = ledger.settle(stamps, paths, chosen, slip)
            audit_cash(stamps, paths, chosen, slip, book, rows)
            matched = ledger.basket(stamps, paths, chosen, slip)
            at = chosen.any(1)
            target = v["swing_truth"].reshape(-1, 8)[at][:, ledger.TARGETS]
            basket_net = tr.after_cost(target, slip).sum() / 2400
            check(abs(matched["net"] - basket_net) < 1e-7, "basket net drift")
            data[level] = {"book": book, "basket": matched}
            for row in rows:
                trades.append(
                    {**row, "asset": assets[row["index"]], "arm": a, "cost": level}
                )
        output[a] = data
    return output, trades


def short_books(stamps, paths, v, total):
    output = {}
    for arm in total:
        mask = v[arm + "_flag"].reshape(-1, 8)
        output[arm] = {}
        for level, slip in LEVELS.items():
            book, pnl = legacy.ledger(stamps, paths[:, :241], mask, slip)
            short._weekly(
                stamps,
                paths[:, :241],
                mask,
                slip,
                book,
                pnl,
                total[arm]["books"]["signal"][level],
            )
            output[arm][level] = book
    legacy.cross_check(output, total)
    return output


def metrics(v, prior, stamps):
    eligible = v["eligible"]
    y = v["swing_truth"][eligible]
    pred = v["swing_pred"][eligible]
    events = v["swing_adverse"][eligible] >= 300 - 1e-9
    risk = assess.tail_stats(v["swing_extreme"][eligible], events)
    constant = assess.tail_stats(np.full(len(events), prior["extreme"]), events)
    market = assess.market(
        {
            "environment": v["swing_environment"],
            **{"fresh_" + k: v["swing_" + k] for k in ("bear", "neutral", "bull")},
        },
        prior["market"],
    )
    flags = decisions(v, stamps)["swing"].ravel()[eligible]
    safe = eligible & ~v["role_unfamiliar"]
    for k in (
        "tail_extreme",
        "fresh_extreme",
        "payoff_extreme",
        "role_mixed",
        "swing_extreme",
    ):
        safe &= v[k] < 0.25
    return {
        "eligible": len(y),
        "mae": float(np.mean(abs(pred - y))),
        "flat_mae": float(abs(y).mean()),
        "bias": float((pred - y).mean()),
        "direction": float(((pred > 0) == (y > 0)).mean()),
        "prior_direction": float(((prior["up"] > 0.5) == (y > 0)).mean()),
        "risk": risk,
        "constant": constant,
        "market": market,
        "positive_net": int((v["swing_net"][eligible] > 0).sum()),
        "positive_margin": int((v["swing_margin"][eligible] > 0).sum()),
        "safe_margin": int((v["swing_margin"][safe] > 0).sum()),
        "selected": int(v["swing_pick"].sum()),
        "traded": int(flags.sum()),
        "chosen_forecast_bp": float(pred[flags].mean()) if flags.any() else None,
        "chosen_real_bp": float(y[flags].mean()) if flags.any() else None,
        "chosen_deep": int(events[flags].sum()),
    }


def verdict(panel, monthly, totals, control, stats):
    failures = []
    if panel == "recent":
        failures.append("diagnostic_only_one_day")
    for period, part in monthly.items():
        metric = part["metrics"]
        if metric["mae"] >= metric["flat_mae"]:
            failures.append(period + ":mae")
        if part["coverage"]["coverage"] != 1.0:
            failures.append(period + ":coverage")
        if metric["traded"] < 30:
            failures.append(period + ":sample")
        for level in LEVELS:
            pair = part["long"]["swing"][level]
            if pair["book"]["net"] <= max(0, pair["basket"]["net"]):
                failures.append(period + ":" + level + ":net")
            if pair["book"]["drawdown_pct"] > 2:
                failures.append(period + ":" + level + ":drawdown")
    if stats["direction"] <= stats["prior_direction"]:
        failures.append("direction")
    if (
        stats["risk"]["events"] == 0
        or stats["risk"]["caught"] < stats["constant"]["caught"]
        or stats["risk"]["brier"] > stats["constant"]["brier"]
    ):
        failures.append("tail")
    for level in LEVELS:
        pair = totals["swing"][level]
        book = pair["book"]
        comp = [b[level]["net"] for b in control.values()] + [
            b[level]["book"]["net"] for a, b in totals.items() if a != "swing"
        ]
        if book["net"] <= max(0.0, pair["basket"]["net"], *comp):
            failures.append(level + ":controls")
        if book["drawdown_pct"] > 2:
            failures.append(level + ":drawdown")
        for k in ("without_best_week", "without_best_ticket"):
            if (book[k] or 0) <= 0:
                failures.append(level + ":" + k)
    return {
        "passed": not failures,
        "failures": sorted(failures),
        "live": False,
        "promotion": False,
        "profit_verified": False,
    }
