"""Adversarial deterministic checks of the locked four-hour sensitivity, no venue access."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_shadow_horizon_score as h


def test_selection_must_cover_both_legs_and_residual_disagreement():
    hurdle = 10000 * (1 / h.cost_factor(0.001, 0.0015) - 1)
    assert 50 < hurdle < 51
    mu = np.array([hurdle, hurdle + 1, hurdle + 4, hurdle + 4])
    sd = np.array([0.0, 2.0, 0.0, 3.0])
    up = np.array([1.0, 0.90, 0.50, 0.51])
    assert h.choose(mu, sd, up).tolist() == [False, False, False, True]


@pytest.mark.parametrize(
    "bad", [(np.nan, 0, 1), (100, -1, 1), (100, 1, 1.1), (100, 1, np.nan)]
)
def test_invalid_prediction_cannot_select(bad):
    with pytest.raises(ValueError):
        h.choose(*(np.array([a]) for a in bad))


@pytest.mark.parametrize("count", [0, 1, 3, 7, 8])
def test_equal_notional_and_deterministic_placebo(count):
    mask = np.arange(8) < count
    a, b, c = [h.exposure(mask, mode, np.random.default_rng(12)) for mode in h.MODES]
    assert a.sum() == b.sum() == c.sum() == count * 25
    assert np.all(b == count * 25 / 8)
    assert sorted(c) == sorted(a)
    np.testing.assert_array_equal(
        c, h.exposure(mask, "shuffle", np.random.default_rng(12))
    )


def test_path_marks_include_instant_liquidation_costs_and_same_size_stress():
    path = np.full((241, 2), 100.0)
    path[40, 0] = 50
    path[-1, 0] = 110
    path[-1, 1] = 97
    marks, base = h.reprice(path, np.array([25.0, 0.0]), 0.0015)
    _, stress = h.reprice(path, np.array([25.0, 0.0]), 0.003)
    qty = 25 / (100 * 1.0015 * 1.001)
    assert marks[0] == pytest.approx(qty * 100 * 0.9985 * 0.999 - 25)
    assert marks[40] == pytest.approx(qty * 50 * 0.9985 * 0.999 - 25)
    assert base["spent"] == pytest.approx(25)
    assert base["gross"] == stress["gross"] == pytest.approx(qty * 10)
    assert base["slippage"] == pytest.approx(qty * 210 * 0.0015)
    assert stress["slippage"] == pytest.approx(2 * base["slippage"])
    assert base["fees"] == pytest.approx(qty * (100.15 + 110 * 0.9985) / 1000)
    assert base["net"] == pytest.approx(110 * qty * 0.9985 * 0.999 - 25)
    assert stress["net"] == pytest.approx(
        qty * (110 * 0.997 * 0.999 - 100 * 1.003 * 1.001)
    )


@pytest.mark.parametrize("bad", [0.0, -100.0, np.inf, np.nan])
def test_missing_minute_or_bad_close_is_not_interpolated(bad):
    path = np.ones((241, 8))
    path[123, 7] = bad
    with pytest.raises(ValueError):
        h.reprice(path, np.ones(8), h.SLIP)
    with pytest.raises(ValueError):
        h.reprice(path[:120], np.ones(8), h.SLIP)


def _turn(start, end, week, low, pnl):
    marks = np.zeros(241)
    marks[95:98] = low
    marks[-1] = pnl
    rec = dict(net=pnl, spent=25.0, gross=pnl + 0.25, fees=0.1, slippage=0.15)
    return dict(
        when=start, end=end, week=week, k=1, ledgers={"signal": {"base": (marks, rec)}}
    )


def test_peak_trough_includes_intra_period_and_full_calendar_week_ablation():
    a = _turn("00", "04", "W1", -2, 5)
    b = _turn("04", "08", "W1", -1, 2)
    c = _turn("12", "16", "W2", -30, -2)
    book = h.ledger([a, b, c], "signal", "base")
    assert book["net"] == 5
    assert book["drawdown_pct"] == pytest.approx(100 * 30 / 407)
    assert book["without_best_week"] == -2
    assert book["best_week"] == "W1"
    assert book["cash"] == 405
    assert book["gross"] == pytest.approx(book["net"] + book["fee"] + book["slip"])
    with pytest.raises(ValueError, match="noncausal"):
        h.ledger([a, a], "signal", "base")
    with pytest.raises(ValueError, match="account"):
        c["ledgers"]["signal"]["base"][1]["fees"] = 0
        h.ledger([c], "signal", "base")


def test_no_orders_no_substitute_zero_yield_or_approval():
    book = h.ledger([], "signal", "base")
    assert book["net"] is book["return_pct"] is book["drawdown_pct"] is None
    assert book["tickets"] == 0
    record = dict(
        quality={"mae": 10, "flat_mae": 10, "accuracy": None, "constant": 0},
        books={mode: dict(base=book, stress=book) for mode in h.MODES},
    )
    failures = h.gate({"blank": record}, record)
    assert "blank:base" in failures["failures"]
    assert not failures["academic_only"] and not failures["profit_verified"]


def test_monthly_and_robustness_gate_never_arms_even_a_perfect_research_fixture():
    book = dict(tickets=30, net=2, drawdown_pct=2, without_best_week=1)
    control = dict(book, net=1)
    record = dict(
        quality={"mae": 9, "flat_mae": 10, "accuracy": 0.51, "constant": 0.50},
        books=dict(
            signal=dict(base=book, stress=book),
            basket=dict(base=control, stress=control),
        ),
    )
    flag = h.gate({"example": record}, record)
    assert flag == dict(
        academic_only=True, failures=[], execution="none", profit_verified=False
    )
    for key, value, cause in [
        ("net", 1, "ex:base"),
        ("tickets", 29, "ex:base"),
        ("drawdown_pct", 2.01, "stress:robustness"),
        ("without_best_week", 0, "base:robustness"),
    ]:
        bad = deepcopy(record)
        bad["books"]["signal"]["base"][key] = value
        assert cause in h.gate({"ex": bad}, bad)["failures"]
