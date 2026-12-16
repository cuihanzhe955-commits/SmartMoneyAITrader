"""Gate regressions. These artificial ledger summaries never enter historical reports."""

from copy import deepcopy

import pytest

from scripts.spot_severity_assess import decision


def example():
    levels = ("base", "stress")
    candidate = {
        "quality": {"mae": 89.0, "flat_mae": 97.0, "accuracy": 0.59, "constant": 0.53},
        "books": {
            "signal": {
                k: {
                    "tickets": 35,
                    "net": 2.0,
                    "drawdown_pct": 0.5,
                    "without_best_week": 0.75,
                }
                for k in levels
            },
            "basket": {k: {"net": 0.5} for k in levels},
        },
        "costs": {k: {"without_best_week": {"net": 0.75}} for k in levels},
    }
    controls = {
        name: {"books": {"signal": {k: {"net": 1.2} for k in levels}}}
        for name in ("old", "old_one", "roles_memory")
    }
    total = {**controls, "joint": candidate}
    metrics = {
        "forecasts": {"all": {"old": {"mae_bp": 111.0}, "fresh": {"mae_bp": 90.0}}},
        "amplitude": {"mae_bp": 80.0, "constant_mae_bp": 99.0},
        "market": {"brier": 0.55, "prior_brier": 0.58},
        "tail": {
            "tail": {"brier": 0.05, "recall": 0.13},
            "fresh": {"brier": 0.04, "recall": 0.13},
        },
    }
    return (
        {"m": deepcopy(total)},
        total,
        {"m": {"coverage": 0.86}},
        metrics,
        {"joint": {k: {"without_best_ticket": 0.4} for k in levels}},
    )


def test_hypothetical_pass_is_never_deployment_authority():
    v = decision(*example())
    assert v["passed"] and not v["failures"]
    assert not v["profit_verified"] and not v["promotion"] and not v["live"]


@pytest.mark.parametrize(
    ("index", "path", "value", "code"),
    [
        (0, "m.joint.books.signal.base.tickets", 29, "m:base"),
        (0, "m.joint.books.signal.stress.net", 0.5, "m:stress"),
        (0, "m.joint.books.signal.base.drawdown_pct", 2.01, "m:base:drawdown"),
        (1, "joint.books.signal.stress.without_best_week", -0.1, "stress:robustness"),
        (1, "joint.costs.base.without_best_week.net", -0.1, "base:without_best_week"),
        (1, "joint.costs.stress.without_best_week", None, "stress:without_best_week"),
        (1, "roles_memory.books.signal.base.net", 2.0, "base:compare:roles_memory"),
        (2, "m.coverage", 0.79, "m:coverage"),
        (3, "market.brier", 0.58, "market_brier"),
        (3, "amplitude.mae_bp", 99.0, "amplitude_error"),
        (3, "forecasts.all.fresh.mae_bp", 112.0, "gross_error"),
        (3, "tail.fresh.recall", 0.12, "tail_recall"),
        (3, "tail.fresh.recall", None, "tail_recall"),
        (3, "tail.fresh.brier", 0.051, "tail_brier"),
        (4, "joint.stress.without_best_ticket", -0.3, "stress:without_best_trade"),
    ],
)
def test_positive_overall_net_alone_never_passes(index, path, value, code):
    args = example()
    target = args[index]
    *names, field = path.split(".")
    for name in names:
        target = target[name]
    target[field] = value
    verdict = decision(*args)
    assert not verdict["passed"] and code in verdict["failures"]
    assert not verdict["promotion"] and not verdict["live"]
