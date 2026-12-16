"""Check the independent ledger against small hand-sized reference paths."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import (
    spot_shadow_attribution as review,
    spot_shadow_horizon_score as scorer,
)


@pytest.mark.parametrize("stress", [1, 2])
def test_unit_revaluation_matches_share_formula(stress):
    path = 230 * np.exp(np.sin(np.arange(241) * 0.032) * 0.032)
    marks, book = review.mark(path, stress)
    expected, costs = scorer.reprice(path[:, None], np.array([25.0]), 0.0015 * stress)
    assert marks == pytest.approx(expected, abs=1e-10)
    assert book == pytest.approx(costs)


def test_marks_count_transient_drawdown():
    curve = review.worst([np.array([-1, 25, 10]), np.array([-10, -12, 20])])
    assert curve["worst_pct"] == pytest.approx((425 - 398) * 100 / 425)
    assert curve["cash"] == 430 and curve["cumulative"] == [10, 30]


def sample():
    m = "2026-02"
    p = dict(assets=list("ABCDEFGH"), holdout=[m])
    prices = np.full((1201, 8), 100.0)
    prices[980, :3] = 93
    prices[1200, :3] = [100, 102, 99]
    estimates = np.array([75, 90, 58, 8, 22, -11, 0, 0.0])
    mask = estimates > 50
    vectors = {
        m + "_" + key: value
        for key, value in dict(
            minute=np.repeat(959, 8),
            flag=mask,
            target=(prices[-1] / 100 - 1) * 10000,
            pred=estimates,
            sd=np.zeros(8),
            up=np.full(8, 0.6),
        ).items()
    }
    row = dict(
        when="2026-02-01T16:01:00+00:00",
        end="2026-02-01T20:01:00+00:00",
        month=m,
        tick=959,
        week="2026-W05",
        k=3,
        symbols=list("ABC"),
        books={"signal": {}},
    )
    totals = {}
    for level, slip in [("base", 0.0015), ("stress", 0.003)]:
        marks, parts = scorer.reprice(prices[960:], mask * 25, slip)
        row["books"]["signal"][level] = parts
        reference = dict(row, ledgers={"signal": {level: (marks, parts)}})
        totals[level] = scorer.ledger([reference], "signal", level)
    full = dict(pooled=dict(books={"signal": totals}))
    return p, vectors, [row], full, lambda *_: prices


def test_ticket_level_matches_full_ledger():
    args = sample()
    rows, slots, curves = review.reconcile(*args)
    desc = review.describe(rows)
    assert len(slots) == desc["moments"] == 1
    assert desc["n"] == desc["max_group"] == 3
    assert desc["after_cost_positive"] == 1 and desc["assets"]["B"]["wins"] == 1
    assert desc["stress_net"] < desc["net"] < 0
    assert desc["net"] == pytest.approx(curves["base"]["cash"] - 400)
    assert desc["without_best_moment"] == desc["without_worst_moment"] == 0


@pytest.mark.parametrize(
    "kind",
    [
        "target",
        "selection",
        "missing",
        "duplicate",
        "asset",
        "price",
        "cost",
        "time",
        "minute",
        "stress",
    ],
)
def test_refuses_disagreement_with_immutable_receipts(kind):
    plan, vectors, events, report, load = sample()
    if kind == "target":
        vectors["2026-02_target"][1] += 0.0001
    elif kind == "selection":
        vectors["2026-02_flag"][1] = False
    elif kind == "missing":
        events.clear()
    elif kind == "duplicate":
        events.append(deepcopy(events[0]))
    elif kind == "asset":
        events[0]["symbols"].reverse()
    elif kind == "price":
        load()[1020, 0] = 1.0
    elif kind == "cost":
        events[0]["books"]["signal"]["base"]["fees"] += 0.0002
    elif kind == "time":
        events[0]["when"] = "2026-02-01T16:00:00+00:00"
    elif kind == "minute":
        vectors["2026-02_minute"][3] = 960
    elif kind == "stress":
        report["pooled"]["books"]["signal"]["stress"]["cash"] += 0.10
    with pytest.raises(ValueError):
        review.reconcile(plan, vectors, events, report, load)
