"""Synthetic checks for the frozen policy's forecast-only diagnostics."""

import json

import numpy as np
import pytest

from scripts import spot_anchor_policy as anchor
from scripts import spot_tide_funnel as funnel


def panel():
    stamps = 1767225600000 + np.arange(4, dtype=np.int64) * 14_400_000
    discount = np.full(4, 10.0)
    n = len(stamps) * 8
    v = {
        key: np.zeros(n)
        for key in (*anchor.SAFETY, "anchor_loss", "anchor_excess", "anchor_extreme")
    }
    v["eligible"] = anchor.old.scope(n)
    v["role_unfamiliar"] = np.zeros(n, dtype=bool)
    adjusted = np.array(
        [
            [100, 100, 500, 20, 500, 51, 100, 100],
            [100, 0, 500, 80, 500, -5, -5, -5],
            [100, -5, 500, 100, 500, -5, -5, -5],
            [100, 100, 500, -5, 500, -5, -5, -5],
        ],
        dtype=float,
    )
    v["anchor_pred"] = adjusted.ravel() + discount.repeat(8)
    v["anchor_loss"][5] = 1
    v["role_mixed"][[6, 7]] = 0.25
    v["anchor_extreme"][7] = 0.25
    v["role_unfamiliar"][16] = True
    v["swing_extreme"][19] = 0.25
    v["peer_rank"] = np.zeros(n)
    v["peer_rank"][1] = 1
    v["peer_rank"][[6, 7, 19]] = 99
    return v, stamps, discount


def test_diagnostics_respect_cost_reserve_vetoes_and_holding_clock():
    v, stamps, discount = panel()
    result = funnel.summarize(v, stamps, discount)
    assert result["steps"] == {
        "eligible": {"rows": 24, "times": 4},
        "up": {"rows": 12, "times": 4},
        "cost": {"rows": 11, "times": 4},
        "reserve": {"rows": 10, "times": 4},
        "safe": {"rows": 6, "times": 3},
        "pick": {"rows": 3, "times": 3},
        "traded": {"rows": 2, "times": 2},
    }
    assert result["vetoes"] == {
        "role_unfamiliar": {"hit": 1, "alone": 1},
        "role_mixed": {"hit": 2, "alone": 1},
        "tail_extreme": {"hit": 0, "alone": 0},
        "fresh_extreme": {"hit": 0, "alone": 0},
        "payoff_extreme": {"hit": 0, "alone": 0},
        "swing_extreme": {"hit": 1, "alone": 1},
        "anchor_extreme": {"hit": 1, "alone": 0},
    }
    assert result["break_even_bp"] == pytest.approx(50.1253, abs=0.0001)
    assert result["multi"] == 2
    assert result["changed"] == 1
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_future_fields_do_not_change_masks_and_discount_can_clear_all_candidates():
    v, stamps, discount = panel()
    baseline = funnel.summarize(v, stamps, discount)
    v["swing_truth"] = np.full(len(v["eligible"]), np.nan)
    v["swing_adverse"] = np.full(len(v["eligible"]), 100_000.0)
    assert funnel.summarize(v, stamps, discount) == baseline
    result = funnel.summarize(v, stamps, discount + 1_000)
    assert result["steps"]["eligible"] == baseline["steps"]["eligible"]
    assert all(
        value == {"rows": 0, "times": 0}
        for step, value in result["steps"].items()
        if step != "eligible"
    )
    assert result["multi"] == result["changed"] == 0
