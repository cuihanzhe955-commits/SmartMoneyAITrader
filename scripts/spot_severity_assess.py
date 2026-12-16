"""Economics and probability checks for the locked four-hour simulation. No training."""

from datetime import UTC, datetime

import numpy as np

from scripts import spot_edge_eval as score
from scripts import spot_model_store as store

check = store.require


def tail_stats(prob, events):
    check(
        prob.shape == events.shape
        and len(prob) > 0
        and events.dtype == bool
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "invalid risk panel",
    )
    alerts = prob >= 0.25
    caught = int((alerts & events).sum())
    rates = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.25), (0.25, 1.01)]
    bins = []
    for lo, hi in rates:
        mask = (prob >= lo) & (prob < hi)
        bins.append(
            {
                "min": lo,
                "n": int(mask.sum()),
                "forecast": float(prob[mask].mean()) if mask.any() else None,
                "observed": float(events[mask].mean()) if mask.any() else None,
            }
        )
    return {
        "count": len(prob),
        "events": int(events.sum()),
        "alerts": int(alerts.sum()),
        "caught": caught,
        "missed": int(events.sum()) - caught,
        "false_alarms": int(alerts.sum()) - caught,
        "recall": float(caught / events.sum()) if events.any() else None,
        "precision": float(caught / alerts.sum()) if alerts.any() else None,
        "brier": float(np.square(prob - events).mean()),
        "bins": bins,
    }


def market(v, prior):
    raw = np.column_stack(
        [v["fresh_" + k] for k in ("bear", "neutral", "bull")]
    ).reshape(-1, 8, 3)
    state = v["environment"].reshape(-1, 8)
    check(
        np.array_equal(state, state[:, :1].repeat(8, axis=1))
        and np.isin(state, [0, 1, 2]).all()
        and np.allclose(raw, raw[:, :1], rtol=0, atol=1e-6)
        and (raw >= 0).all()
        and np.isfinite(raw).all()
        and np.allclose(raw.sum(-1), 1),
        "invalid common market predictions",
    )
    prob = raw[:, 0]
    actual = state[:, 0]
    target = np.eye(3)[actual]
    prior = np.asarray(prior, dtype=float)
    check(
        prior.shape == (3,) and (prior >= 0).all() and abs(prior.sum() - 1) < 1e-9,
        "bad market prior",
    )
    chosen = prob.argmax(1)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (actual, chosen), 1)
    return {
        "timestamps": len(chosen),
        "confusion_rows_true": cm.tolist(),
        "forecast_counts": np.bincount(chosen, minlength=3).tolist(),
        "accuracy": float((chosen == actual).mean()),
        "prior_accuracy": float((actual == prior.argmax()).mean()),
        "brier": float(np.square(prob - target).sum(1).mean()),
        "prior_brier": float(np.square(prior - target).sum(1).mean()),
    }


def error(v, mask):
    check(mask.dtype == bool and not (mask & ~v["eligible"]).any(), "context mask")
    if not mask.any():
        return {"rows": 0}
    y = v["truth"][mask]
    result = {
        "rows": len(y),
        "actual_bp": float(y.mean()),
        "absolute_bp": float(np.abs(y).mean()),
        "deep_moves": int((v["observed_adverse"][mask] >= 300 - 1e-9).sum()),
    }
    for name in ("old", "tail", "fresh", "joint"):
        pred = v[name + "_pred"][mask]
        result[name] = {
            "mean_bp": float(pred.mean()),
            "bias_bp": float((pred - y).mean()),
            "mae_bp": float(np.abs(pred - y).mean()),
            "rmse_bp": float(np.sqrt(np.mean(np.square(pred - y)))),
        }
    return result


def diagnostics(v, cal, absolute_constant):
    eligible = v["eligible"]
    original = v["roles_memory_flag"]
    final = v["joint_flag"]
    check(
        not (original & ~eligible).any() and not (final & ~original).any(),
        "new candidate admitted",
    )
    y = v["truth"][eligible]
    draw = v["observed_adverse"][eligible]
    severe = draw >= 300 - 1e-9
    net_ok = v["joint_net"] > 0
    risk_ok = v["fresh_extreme"] < 0.25
    check(np.array_equal(final, original & net_ok & risk_ok), "unexplained trade")
    distribution = {
        "all": eligible,
        "old": v["old_flag"],
        "original": original,
        "joint": final,
        "filtered": original & ~final,
    }
    predicted = np.column_stack(
        [v["fresh_" + k] for k in ("bear", "neutral", "bull")]
    ).argmax(1)
    for i, name in enumerate(("bear", "flat", "bull")):
        distribution["forecast_" + name] = original & (predicted == i)
    magnitude = v["fresh_magnitude"][eligible]
    return {
        "market": market(v, cal["market_prior"]),
        "amplitude": {
            "mae_bp": float(np.abs(magnitude - np.abs(y)).mean()),
            "constant_bp": float(absolute_constant),
            "constant_mae_bp": float(np.abs(np.abs(y) - absolute_constant).mean()),
        },
        "tail": {
            k: tail_stats(v[k + "_extreme"][eligible], severe)
            for k in ("tail", "fresh")
        },
        "q90_coverage": {
            k: float((draw <= v[k + "_q90"][eligible]).mean())
            for k in ("tail", "fresh")
        },
        "forecasts": {k: error(v, m) for k, m in distribution.items()},
        "filter": {
            "original": int(original.sum()),
            "joint": int(final.sum()),
            "net_only": int((original & ~net_ok & risk_ok).sum()),
            "risk_only": int((original & net_ok & ~risk_ok).sum()),
            "both": int((original & ~net_ok & ~risk_ok).sum()),
        },
    }


def decision(monthly, total, coverage, stats, attrib):
    def map_names(row):
        return {("edge" if name == "joint" else name): v for name, v in row.items()}

    verdict = score.assess(
        {m: map_names(r) for m, r in monthly.items()}, map_names(total), coverage
    )
    fails = verdict["failures"]
    for level in score.LEVELS:
        if (attrib["joint"][level]["without_best_ticket"] or 0) <= 0:
            fails.append(level + ":without_best_trade")
    common = stats["forecasts"]["all"]
    if common["fresh"]["mae_bp"] >= common["old"]["mae_bp"]:
        fails.append("gross_error")
    if stats["amplitude"]["mae_bp"] >= stats["amplitude"]["constant_mae_bp"]:
        fails.append("amplitude_error")
    if stats["market"]["brier"] >= stats["market"]["prior_brier"]:
        fails.append("market_brier")
    before, after = stats["tail"]["tail"], stats["tail"]["fresh"]
    if after["brier"] >= before["brier"]:
        fails.append("tail_brier")
    if (
        after["recall"] is None
        or before["recall"] is None
        or after["recall"] < before["recall"]
    ):
        fails.append("tail_recall")
    verdict["passed"] = not fails
    return verdict


def weeks(tickets, arm):
    """Delete the highest aggregate ISO week, without moving remaining fills in time."""
    returns = {}
    for x in tickets:
        if x["arm"] == arm:
            key = datetime.fromtimestamp(x["entry_ms"] / 1000, UTC).strftime("%G-W%V")
            returns[key] = returns.get(key, 0.0) + float(x["cashflows"]["base"]["net"])
    best = max(returns, key=returns.get) if returns else None
    return {
        "weeks": returns,
        "best": best,
        "without_best_week": sum(v for k, v in returns.items() if k != best)
        if len(returns) > 1
        else None,
    }
