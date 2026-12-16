"""Synthetic unit tests for weekly_learning_policy."""
from datetime import date, timedelta
import pytest

from scripts import weekly_learning_policy as policy


def _book(nets, *, dd=4.0, valid=True, capital=400.0, offset=0):
    d0 = date(2026, 1, 5) + timedelta(days=offset)
    weeks = [
        dict(start=str(d0 + timedelta(days=7 * i)), capital=capital, net=n)
        for i, n in enumerate(nets)
    ]
    return dict(valid=valid, net=sum(nets), dd=dd, weeks=weeks)


def test_confidence_12_of_16_boundary_and_failures():
    pass_12 = [0.1] * 12 + [0.0] * 4
    res = policy.confidence(pass_12, 0.05)
    assert res["votes"] == 12
    assert res["edge"] > res["spread_sd"]
    assert res["passes"] is True

    fail_11 = [0.1] * 11 + [0.0] * 5
    res_11 = policy.confidence(fail_11, 0.05)
    assert res_11["votes"] == 11
    assert res_11["edge"] > res_11["spread_sd"]
    assert res_11["passes"] is False

    high_disp = [0.1] * 12 + [-0.25] * 4
    res_disp = policy.confidence(high_disp, 0.05)
    assert res_disp["votes"] == 12
    assert res_disp["edge"] > 0.0
    assert res_disp["edge"] <= res_disp["spread_sd"]
    assert res_disp["passes"] is False

    assert policy.confidence(pass_12, 0.0)["passes"] is False
    assert policy.confidence(pass_12, -0.02)["passes"] is False

    with pytest.raises(ValueError):
        policy.confidence([0.1] * 15, 0.05)
    with pytest.raises(ValueError):
        policy.confidence([0.1] * 17, 0.05)


def test_select_credible_rotation_vs_refusal_conserves_notional():
    symbols = ("AAA", "BBB")
    active = {s: (True, [0.0] * 28) for s in symbols}

    credible = {
        "AAA": [[0.0, 0.0, 0.04, 0.0, 0.7]] * 16,
        "BBB": [[0.0, 0.0, 0.0, 0.0, 0.3]] * 16,
    }
    rot = policy.select(symbols, active, credible)
    assert rot["targets"]["half"] == {"AAA": 200.0, "BBB": 200.0}
    assert rot["targets"]["neural"] == {"AAA": 300.0, "BBB": 100.0}
    assert rot["targets"]["confident"] == {"AAA": 300.0, "BBB": 100.0}
    assert rot["shifts"]["confident"] == rot["shifts"]["neural"]
    assert rot["confidence"]["passes"] is True
    for arm in ("half", "neural", "confident"):
        assert sum(rot["targets"][arm].values()) == pytest.approx(400.0)

    unconvincing = {
        "AAA": [[0.0, 0.0, 0.125, 0.0, 0.6]] * 10 + [[0.0, 0.0, -0.0625, 0.0, 0.6]] * 6,
        "BBB": [[0.0, 0.0, 0.0, 0.0, 0.4]] * 16,
    }
    refused = policy.select(symbols, active, unconvincing)
    assert refused["targets"]["neural"] == {"AAA": 300.0, "BBB": 100.0}
    assert refused["targets"]["confident"] == refused["targets"]["half"] == {"AAA": 200.0, "BBB": 200.0}
    assert refused["shifts"]["neural"] is not None
    assert refused["shifts"]["confident"] is None
    assert refused["confidence"]["passes"] is False
    for arm in ("half", "neural", "confident"):
        assert sum(refused["targets"][arm].values()) == pytest.approx(400.0)


def test_support_coverage_spread_drawdown_ledger_and_alignment():
    base = [1.0] * 26
    gain = [2.0] * 26

    supported = policy.support(dict(confident=_book(gain, dd=4.0), half=_book(base, dd=5.0)), 5)
    assert supported["allowed"] is True
    assert supported["reason"] == "supported"
    assert supported["active_weeks"] == 5
    assert supported["excess"] == 26.0
    assert supported["ex_best"] == 25.0

    low_cov = policy.support(dict(confident=_book(gain, dd=4.0), half=_book(base, dd=5.0)), 4)
    assert low_cov["allowed"] is False
    assert low_cov["reason"] == "low_coverage"

    top_only = [11.0] + [1.0] * 25
    weak = policy.support(dict(confident=_book(top_only, dd=4.0), half=_book(base, dd=5.0)), 5)
    assert weak["allowed"] is False
    assert weak["reason"] == "weak_spread"
    assert weak["excess"] == 10.0
    assert weak["ex_best"] == 0.0

    dd_half = policy.support(dict(confident=_book(gain, dd=5.5), half=_book(base, dd=5.0)), 5)
    assert dd_half["allowed"] is False
    assert dd_half["reason"] == "drawdown"

    dd_cap = policy.support(dict(confident=_book(gain, dd=8.5), half=_book(base, dd=10.0)), 5)
    assert dd_cap["allowed"] is False
    assert dd_cap["reason"] == "drawdown"

    bad_a = policy.support(dict(confident=_book(gain, valid=False), half=_book(base)), 5)
    bad_h = policy.support(dict(confident=_book(gain), half=_book(base, valid=False)), 5)
    assert bad_a["allowed"] is False and bad_a["reason"] == "missing_execution"
    assert bad_h["allowed"] is False and bad_h["reason"] == "missing_execution"

    with pytest.raises(ValueError, match="Mismatched"):
        policy.support(dict(confident=_book(gain, offset=1), half=_book(base)), 5)
    with pytest.raises(ValueError, match="Unreconciled"):
        policy.support(dict(confident=_book(gain, capital=401.0), half=_book(base)), 5)
    with pytest.raises(ValueError, match="26"):
        policy.support(dict(confident=_book(gain[:25]), half=_book(base[:25])), 5)
    with pytest.raises(ValueError):
        policy.support(dict(confident=_book(gain), half=_book(base[:25])), 5)
