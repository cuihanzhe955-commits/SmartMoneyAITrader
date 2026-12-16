"""Regression checks independent of local datasets and GPU availability."""

import copy

import numpy as np
import pytest

from scripts import spot_calibrated_eval as evaluate
from scripts import spot_calibrated_verify as verify
from scripts import spot_netprofit_train as costs


def ticket_fixture():
    assets = ["BCH", "BNB", "BTC", "DOT", "ETH", "LTC", "TRX", "UNI"]
    p = {"targets": ["BCH", "BNB", "DOT", "LTC", "TRX", "UNI"], "arms": ["cal15"], "assets": assets}
    v = {
        "cal15_flag": np.arange(8) == 0,
        "timestamp": np.full(8, 18000000),
        "truth": np.full(8, 100.0),
        "cal15_net": costs.after_cost(np.full(8, 75.0), costs.SLIP),
        "cal15_pred": np.full(8, 75.0),
    }
    paths = np.full((1, 241, 8), 100.0)
    paths[:, -1, :] = 101.0
    batch = (np.array([18000000]), paths, v, ("cal15",))
    rows = list(evaluate.score.tickets(batch, assets, "cal15"))
    ledger = {}
    for level, values in rows[0]["cashflows"].items():
        ledger[level] = {"net": values["net"], "cash": 400 + values["net"]}
    return {"total": {"cal15": {"books": {"signal": ledger}}}}, v, rows, p


def test_both_cost_ledgers_use_same_quantity_with_correct_fees():
    records = verify.verify_tickets(*ticket_fixture())["cal15"]
    assert records["base"] > records["stress"] > 0
    for level, slip in (("base", 0.0015), ("stress", 0.003)):
        cost = costs.after_cost(100, slip) * 25 / 10000
        assert records[level] == pytest.approx(cost)


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "fee", "timing", "asset", "cash", "negative", "forecast", "truth"]
)
def test_detects_broken_ledgers(defect):
    result, v, rows, p = ticket_fixture()
    row = rows[0]
    if defect == "missing":
        rows.clear()
    elif defect == "duplicate":
        rows.append(copy.deepcopy(row))
    elif defect == "fee":
        row["cashflows"]["stress"]["fees"] = 0.0
    elif defect == "timing":
        row["entry_ms"] -= 60000
    elif defect == "asset":
        row["asset"] = "BTC"
    elif defect == "cash":
        result["total"]["cal15"]["books"]["signal"]["base"]["cash"] += 1.0
    elif defect == "forecast":
        row["predicted_net_bp"] += 1.0
    elif defect == "truth":
        v["truth"] += 1.0
    else:
        v["cal15_net"][0] = row["predicted_net_bp"] = -5.0
    with pytest.raises(ValueError):
        verify.verify_tickets(result, v, rows, p)


def test_zero_trades_are_not_counted_as_a_pass():
    levels = {
        "base": {"net": None, "tickets": 0, "drawdown_pct": None, "without_best_week": None},
        "stress": {"net": None, "tickets": 0, "drawdown_pct": None, "without_best_week": None},
    }
    stats = {
        "quality": {"mae": 1.0, "flat_mae": 2.0, "accuracy": 0.6, "constant": 0.53},
        "books": {"signal": levels, "basket": levels},
        "costs": {"base": {"without_best_week": None}, "stress": {"without_best_week": None}},
    }
    report = {"scratch": stats, "cal15": stats, "old": stats, "edge": stats}
    diag = {"comparison": {"all": {"scratch": {"raw_mae": 1.0}}}, "raw_mae": 0.9, "adjusted_mae": 0.5}
    verdict = evaluate.assess({"month": report}, report, {"month": {"coverage": 1.0}}, diag)
    assert verdict["passed"] is verdict["promotion"] is verdict["live"] is False
    assert "month:base" in verdict["failures"]
    assert "stress:without_best_week" in verdict["failures"]
