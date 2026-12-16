"""Payoff integration tests. No archives, credentials or GPU needed."""

import numpy as np
import pytest

from scripts import spot_payoff_eval as ev


def fixture():
    v = {
        k: np.zeros(8)
        for k in (
            "tail_loss",
            "tail_excess",
            "tail_extreme",
            "role_mixed",
            "fresh_extreme",
        )
    }
    v["role_unfamiliar"] = np.zeros(8, bool)
    v["eligible"] = np.array([1, 1, 0, 1, 0, 1, 1, 1], bool)
    fresh = {k: np.zeros(8) for k in ("loss", "excess", "extreme")}
    fresh["pred"] = np.array([170, 160, 1500, 140, 900, 130, 120, 110], float)
    return v, fresh


@pytest.mark.parametrize(
    "key", ["tail_extreme", "fresh_extreme", "role_mixed", "extreme", "role_unfamiliar"]
)
def test_selection_honours_all_risk_sources(key):
    v, f = fixture()
    (v if key in v else f)[key][0] = True if key == "role_unfamiliar" else 0.25
    got = ev.predictions(v, f)
    assert np.flatnonzero(got["payoff_flag"]).tolist() == [1]
    assert ev.ledger._payoff_mask(got, (1, 8))[0, 1]


@pytest.mark.parametrize(
    "field", ["drop", "environment", "timestamp", "truth", "observed_adverse"]
)
def test_no_outcome_during_selection(field):
    v, f = fixture()
    v[field] = np.zeros(8)
    with pytest.raises(ValueError, match="premature"):
        ev.predictions(v, f)


def test_profit_cannot_override_bad_risk_and_dependency(monkeypatch):
    monkeypatch.setattr(
        ev.score, "assess", lambda *args: {"failures": [], "passed": True}
    )
    totals = {arm: {"estimates": {"all": {"mae": 10.0}}} for arm in ("payoff", "old")}
    risks = {
        "payoff": {"recall": 0.4, "caught": 4, "brier": 0.5},
        "tail": {"caught": 5, "brier": 0.45},
    }
    attrib = {
        "payoff": {
            "base": {"without_best_ticket": 0.0},
            "stress": {"without_best_ticket": 1.0},
        }
    }
    decision = ev.decision({}, totals, {}, risks, attrib)
    assert not decision["passed"]
    assert set(decision["failures"]) == {
        "signed_mae",
        "extreme_recall",
        "extreme_brier",
        "base:without_best_ticket",
    }
