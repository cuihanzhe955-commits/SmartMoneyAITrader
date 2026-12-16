import numpy as np
import pytest

from scripts import spot_edge_guard as guard
from scripts import spot_edge_model as edge


def sample():
    eligible = edge.investible(8)
    v = {"eligible": eligible}
    for k, indices in {"old": [0, 1, 3, 7], "price": [1, 3], "edge": [3, 5, 7]}.items():
        f = np.zeros(8, bool)
        f[indices] = True
        v[k + "_flag"] = f
        for field, x in {
            "win": 0.8,
            "stress": 50,
            "buffer": 20,
            "net": 80,
            "pred": 130,
            "up": 0.7,
            "sd": 22,
            "loss": 0.1,
        }.items():
            v[k + "_" + field] = np.full(8, x, float)
    return v


def test_candidate_can_veto_but_never_create_a_position():
    v = sample()
    old = v["old_flag"].copy()
    guard.veto(v)
    np.testing.assert_array_equal(np.flatnonzero(v["guard_flag"]), [1, 3, 7])
    np.testing.assert_array_equal(v["old_flag"], old)
    assert not v["guard_flag"][5] and v["edge_flag"][5]
    assert v["guard_flag"].sum() == 3


@pytest.mark.parametrize("fault", ["outside", "cost", "probability", "context", "original"])
def test_guard_rejects_invalid_support(fault):
    v = sample()
    if fault == "outside":
        v["price_flag"][5] = True
    elif fault == "cost":
        v["edge_stress"][3] = v["edge_buffer"][3]
    elif fault == "probability":
        v["price_win"][3] = 0.5
    elif fault == "context":
        v["old_flag"][2] = True
    else:
        v["old_net"][3] = 0
    with pytest.raises(ValueError):
        guard.veto(v)


def test_guard_cannot_take_credit_for_missing_trades():
    a = {"quality": {"mae": 1, "flat_mae": 2, "accuracy": 0.6, "constant": 0.5}, "books": {}, "costs": {}}
    a["books"] = {"signal": {}, "basket": {}}
    for k in ["base", "stress"]:
        a["books"]["signal"][k] = {"net": 2, "tickets": 20, "drawdown_pct": 0.3, "without_best_week": 1}
        a["books"]["basket"][k] = {"net": 1}
        a["costs"][k] = {"without_best_week": {"net": 1}, "net_per_ticket": 0.1}
    results = {"old": a, "edge": a, "guard": a}
    verdict = guard.verdict({"m": results}, results, {"m": {"coverage": 1.0}})
    assert not verdict["passed"]
    assert "m:base" in verdict["failures"]
    assert "stress:per_ticket" in verdict["failures"]
