"""Test the full decision waterfall and independent economic gates without any external data."""

import numpy as np
import pytest

from scripts import spot_payoff_eval as control
from scripts import spot_swing_economics as e


def sample():
    stamps = 1767312000000 + np.arange(7, dtype=np.int64) * 14400000
    n = len(stamps) * 8
    paths = np.full((len(stamps), 721, 8), 100.0)
    paths[0, 400, 0] = 94.0
    paths[0, 700:, 0] = 102.0
    paths[3, 700:, 0] = 99.0
    paths[6, 700:, 0] = 103.0
    v = {
        k: np.zeros(n)
        for k in (
            "tail_loss",
            "tail_excess",
            "tail_extreme",
            "fresh_extreme",
            "role_mixed",
        )
    }
    v["role_unfamiliar"] = np.zeros(n, bool)
    v["eligible"] = e.model.scope(n)
    v.update(
        {
            k + "_flag": np.zeros(n, bool)
            for k in ("old", "old_one", "roles_memory", "joint")
        }
    )
    v = control.predictions(
        v, {k: np.zeros(n) for k in ("pred", "extreme", "loss", "excess")}
    )
    raw = {k: np.zeros(n) for k in ("pred", "extreme", "loss", "excess")}
    raw["pred"][::8] = 120.0
    pick, net, margin = e.model.rank(v, raw)
    v.update({"swing_" + k: val for k, val in raw.items()})
    v.update(
        swing_net=net,
        swing_margin=margin,
        swing_pick=pick,
        truth=np.zeros(n),
        observed_adverse=np.zeros(n),
        timestamp=stamps.repeat(8),
        swing_truth=((paths[:, -1] / 100 - 1) * 1e4).ravel(),
        swing_adverse=((1 - paths.min(1) / 100) * 1e4).ravel(),
    )
    return stamps, paths, v


def test_joint_entry_and_independent_marking():
    t, paths, v = sample()
    b, rows = e.long_books(t, paths, v, list("abcdefgh"))
    assert b["swing"]["base"]["book"]["tickets"] == 3
    assert b["swing"]["base"]["book"]["drawdown_pct"] > 0.37
    assert b["swing"]["base"]["book"]["net"] > b["swing"]["stress"]["book"]["net"]
    assert len(rows) == 6 and len({r["time"] for r in rows}) == 3
    assert [r["time"] for r in rows[:3]] == t[::3].tolist()
    for k in range(3):
        assert rows[k]["units"] == rows[k + 3]["units"]


@pytest.mark.parametrize(
    "key",
    [
        "swing_margin",
        "swing_net",
        "swing_truth",
        "swing_adverse",
        "swing_pick",
        "timestamp",
        "payoff_extreme",
    ],
)
def test_tampering_caught_before_settlement(key):
    t, paths, v = sample()
    if key == "swing_pick":
        v[key][0] = False
    else:
        v[key][0] += 1
    with pytest.raises(ValueError):
        e.audit_mask(v, t, paths)


def test_cash_or_one_good_week_is_not_success():
    total = {
        a: {
            k: {
                "book": {
                    "net": 1 if a == "swing" else 0,
                    "drawdown_pct": 1,
                    "without_best_week": None,
                    "without_best_ticket": 0.5,
                },
                "basket": {"net": 0.5},
            }
            for k in e.LEVELS
        }
        for a in e.LONG
    }
    metric = {
        "flat_mae": 111,
        "mae": 100,
        "traded": 30,
        "direction": 0.55,
        "prior_direction": 0.5,
        "risk": {"events": 3, "caught": 2, "brier": 0.1},
        "constant": {"caught": 1, "brier": 0.2},
    }
    monthly = {
        "period": {"coverage": {"coverage": 1.0}, "metrics": metric, "long": total}
    }

    def verdict(panel):
        return e.verdict(panel, monthly, total, {}, metric)

    assert set(verdict("cross")["failures"]) == {
        "base:without_best_week",
        "stress:without_best_week",
    }
    for row in total["swing"].values():
        row["book"]["without_best_week"] = 0.2
    assert verdict("cross")["passed"] and not verdict("recent")["passed"]
    metric["traded"] = 0
    assert "period:sample" in verdict("cross")["failures"]
