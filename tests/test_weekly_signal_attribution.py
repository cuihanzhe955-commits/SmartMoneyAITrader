from datetime import date
from types import SimpleNamespace

import pytest

from scripts.weekly_signal_attribution import account, compare, label_rows, score


def _bar(close):
    return SimpleNamespace(close=close)


def _win(deployed, gross, fee, low1):
    end_cash = 100.0 + gross - fee
    return {
        "ledger": [
            {"day": "d1", "units": 1.0, "price": deployed, "fee": 0.0, "cash": 100.0 - deployed},
            {"day": "d2", "units": -1.0, "price": deployed + gross, "fee": fee, "cash": end_cash},
        ],
        "equity": [
            {"day": "d1", "nav": 100.0, "high": 100.0, "low": low1},
            {"day": "d2", "nav": end_cash, "high": end_cash, "low": end_cash},
        ],
        "end_nav_usdt": end_cash,
        "net_usdt": gross - fee,
        "gross_usdt": gross,
        "fees_usdt": fee,
        "slippage_usdt": 0.0,
        "fills": 2,
    }


def test_label_rows_and_score():
    tape = {
        "AAA": {
            date(2026, 1, 1): _bar(100.0),
            date(2026, 1, 8): _bar(102.0),
            date(2026, 1, 12): _bar(100.0),
            date(2026, 1, 15): _bar(102.0),
        },
        "BBB": {date(2026, 1, 1): _bar(50.0), date(2026, 1, 8): _bar(55.0)},
    }
    orders = [
        {"fill": "2026-01-01", "signals": {"AAA": {"target": 0.04, "model_score": 0.9}, "BBB": {"target": 0, "model_score": 0.8}}},
        {"fill": "2026-01-08", "signals": {"AAA": {"target": 0.02, "model_score": 0.1}}},
        {"fill": "2026-01-12", "signals": {"AAA": {"target": 0.04, "model_score": 0.7}}},
    ]
    rows = list(label_rows(tape, orders, date(2026, 1, 15)))
    assert len(rows) == 3
    assert all(r["symbol"] == "AAA" for r in rows)
    assert rows[0]["y"] == 1 and rows[0]["gross"] == pytest.approx(0.02)
    assert rows[1]["y"] == 0 and rows[1]["gross"] == pytest.approx(0.0)
    assert "y" not in rows[2] and "gross" not in rows[2]

    res = score(rows, prior=0.5)
    assert res["n"] == 2 and res["incomplete"] == 1
    assert res["groups"]["0.04"] == {"n": 1, "positives": 1, "mean_gross_pct": pytest.approx(2.0)}
    assert res["groups"]["0.02"] == {"n": 1, "positives": 0, "mean_gross_pct": pytest.approx(0.0)}
    assert res["brier"] == pytest.approx(0.01)
    assert res["constant"] == pytest.approx(0.25)
    assert res["brier"] < res["constant"]


def test_account_scaling_and_invalid_scale():
    win = _win(40.0, 4.0, 1.0, 90.0)
    full = account([win], 100.0, scale=1.0)
    half = account([win], 100.0, scale=0.5)
    for key in ("quote_days", "mean_exposure_pct", "net_usdt", "gross_usdt", "fees_usdt", "chained_dd_pct"):
        assert half[key] == pytest.approx(0.5 * full[key])
    assert half["chained_dd_pct"] > 0
    with pytest.raises(ValueError):
        account([win], 100.0, scale=1.1)


def test_compare_matching_identity_and_descriptive_control():
    w1, w2 = _win(40.0, 4.0, 0.0, 90.0), _win(40.0, 4.0, 0.0, 90.0)
    same = compare({"rules": [w1], "local_ml": [w1]}, 100.0)
    assert same["descriptive_only"]["scale"] == pytest.approx(1.0)
    assert same["descriptive_only"]["quote_days"] == pytest.approx(same["accounts"]["local_ml"]["quote_days"])
    assert same["timing"] == {
        "net_delta_usdt": pytest.approx(0.0), "dd_reduction_pp": pytest.approx(0.0),
        "ex_best_delta": pytest.approx(0.0), "better": 0, "worse": 0,
    }

    m1, m2 = _win(20.0, 5.0, 0.0, 97.0), _win(20.0, 1.0, 0.0, 97.0)
    diff = compare({"rules": [w1, w2], "local_ml": [m1, m2]}, 100.0)
    assert diff["accounts"]["rules"]["scale"] == 1.0
    assert diff["descriptive_only"]["scale"] == pytest.approx(0.5)
    assert diff["descriptive_only"]["quote_days"] == pytest.approx(diff["accounts"]["local_ml"]["quote_days"])
    assert diff["timing"]["net_delta_usdt"] == pytest.approx(2.0)
    assert diff["timing"]["ex_best_delta"] == pytest.approx(-1.0)
    assert diff["timing"]["better"] == 1 and diff["timing"]["worse"] == 1
    assert diff["timing"]["dd_reduction_pp"] > 0
