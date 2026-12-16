import numpy as np
import pytest

from scripts import spot_consensus_data as data
from scripts import spot_consensus_eval as ev
from scripts import spot_consensus_train as trainer
from scripts import spot_netprofit_train as tr


def scores():
    # One strong opportunity, an old veto, a weak edge, uncertain magnitude,
    # no direction, a marginal cost case and a new second model opportunity.
    n = 7
    old = {
        "old_flag": np.array([True, False, True, True, True, True, True]),
        "old_pred": np.array([145.0, 150.0, 80.0, 130.0, 130.0, 100.0, 140.0]),
        "old_sd": np.zeros(n),
        "net_net": np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0]),
        "net_net_sd": np.zeros(n),
        "net_up": np.full(n, 0.51),
        "net_buy": np.zeros(n),
    }
    second = {
        "pred": np.array([145.0, 140.0, 80.0, 140.0, 130.0, 100.0, 140.0]),
        "sd": np.array([4.0, 0.0, 1.0, 100.0, 0.0, 0.0, 0.0]),
        "up": np.array([0.6, 0.9, 0.6, 0.9, 0.5, 0.8, 0.51]),
        "loss": np.full(n, 0.2),
    }
    return old, second


def test_old_is_only_source_and_consensus_requires_more_than_gross_break_even():
    v, s = scores()
    r = ev.screen(v, s)
    np.testing.assert_array_equal(r["agree_flag"], [1, 0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(r["updated_flag"], [1, 0, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(r["consensus_flag"], [1, 0, 0, 0, 0, 0, 1])
    assert not (r["consensus_flag"] & ~v["old_flag"]).any()
    assert r["conservative_net_bp"][5] > 0
    assert r["forecast_cost_bp"][5] > r["conservative_net_bp"][5]
    assert (r["conservative_stress_bp"][r["consensus_flag"]] > 0).all()
    selected = r["consensus_flag"]
    assert (r["conservative_gross_bp"][selected] >= 2 * r["forecast_cost_bp"][selected]).all()


def test_forecast_cost_threshold_exactly_matches_execution_accounting():
    v, s = scores()
    r = ev.screen(v, s)
    lower = (v["old_pred"] - v["old_sd"] + s["pred"] - s["sd"]) / 2
    for j, point in enumerate(lower):
        path = np.linspace(100.0, 100 * (1 + point / 10000), 241)[:, None]
        for level, slip in (("conservative_net_bp", 0.0015), ("conservative_stress_bp", 0.003)):
            _, parts = ev.ev.books.reprice(path, np.array([25.0]), slip)
            assert parts["net"] * 400 == pytest.approx(r[level][j])
            if slip == 0.0015:
                assert (parts["fees"] + parts["slippage"]) * 400 == pytest.approx(r["forecast_cost_bp"][j])


def test_abstention_is_allowed_old_buy_and_realized_labels_are_irrelevant():
    v, s = scores()
    m = ev.screen(v, s)
    v["truth"] = np.arange(7) * 9000
    v["net_buy"][:] = 1.0
    for k, a in ev.screen(v, s).items():
        np.testing.assert_array_equal(a, m[k])
    s["up"][:] = 0.5
    assert not ev.screen(v, s)["consensus_flag"].any()
    v["net_up"][:] = 0.5
    assert not ev.screen(v, s)["agree_flag"].any()


@pytest.mark.parametrize("key,value", [("loss", np.inf), ("pred", np.nan), ("sd", -1.0), ("up", 1.0001)])
def test_invalid_estimates_fail_before_selection(key, value):
    v, s = scores()
    s[key][0] = value
    with pytest.raises(ValueError):
        ev.screen(v, s)


def test_decode_inverts_cost_and_scale_but_preserves_member_uncertainty():
    scale = np.array([90.0, 100.0, 110.0])
    gross = np.array([[120.0, -50.0, 10.0], [130.0, -40.0, 10.0]])
    y = np.zeros((2, 3, 5))
    y[:, :, 0] = (tr.after_cost(gross, 2 * tr.SLIP) - tr.after_cost(0.0, 2 * tr.SLIP)) / scale
    decoded = trainer.decode(y, scale)
    np.testing.assert_allclose(decoded["pred"], gross.mean(0))
    np.testing.assert_allclose(decoded["sd"], gross.std(0))
    assert np.all(decoded["up"] == 0.5)
    with pytest.raises(ValueError):
        trainer.decode(y, np.zeros(3))


def test_calendar_excludes_whole_bad_month_and_rejects_insufficient_coverage():
    p = {
        "fit": [f"2022-{i:02}" for i in range(1, 10)],
        "primary": ["2022-10", "2022-11", "2022-12", "2023-01"],
    }
    dates = p["fit"] + p["primary"]
    assert data.coverage(p, dates[:-1]) == (p["fit"], p["primary"][:3])
    for subset in [dates[:-2], dates[4:]]:
        with pytest.raises(ValueError):
            data.coverage(p, subset)
    with pytest.raises(ValueError):
        data.month_prices(p, {}, p["primary"][0], "fit")


def test_empty_consensus_is_not_a_pass():
    stamps = np.array([1640995200000, 1641009600000])
    prices = np.full((2, 241, 8), 100.0)
    prices[:, -1, :] = np.array([102.0, 103.0, 99.0, 98.0, 101.0, 100.0, 99.0, 95.0])
    v = {
        "timestamp": np.repeat(stamps, 8),
        "truth": ((prices[:, -1] / 100.0 - 1) * 1e4).ravel(),
        "drop": (prices[:, 1:].min(axis=1) < 99.5).ravel(),
    }
    names = ("old", "agree", "updated", "consensus")
    for name in names:
        v.update(
            {
                name + "_pred": np.full(16, 120.0),
                name + "_net": np.full(16, tr.after_cost(120.0, tr.SLIP)),
                name + "_sd": np.full(16, 10.0),
                name + "_up": np.full(16, 0.75),
                name + "_loss": np.full(16, 0.10),
                name + "_flag": np.zeros(16, dtype=bool),
            }
        )
    r = ev.analyze((stamps, prices, v, names))
    g = ev.verdict({"m": r}, r, False)
    assert not g["passed"] and not g["promotion"] and not g["live"]
    assert "incomplete_months" in g["reasons"] and "base:ex_best_week" in g["reasons"]
    assert r["consensus"]["costs"]["base"]["net_per_ticket"] is None
