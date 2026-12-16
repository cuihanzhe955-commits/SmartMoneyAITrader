"""Use fixed model outputs to exercise the integrated replay without any market service."""

import numpy as np
import pytest

from scripts import spot_tail_roles as roles
from scripts.spot_netprofit_train import SLIP, after_cost


def panel():
    pred = np.full(16, 140.0)
    net = after_cost(pred, SLIP)
    flag = np.zeros(16, dtype=bool)
    flag[[0, 1, 8, 9]] = True
    loss = np.full(16, 0.6)
    extreme = np.full(16, 0.20)
    extreme[0] = 0.25
    eligible = ~np.isin(np.arange(16) % 8, [2, 4])
    return [
        flag,
        pred,
        net,
        loss,
        extreme,
        np.zeros(16),
        eligible,
        np.zeros(12),
        np.ones(12),
        1.0,
    ]


def test_vote_is_veto_only_and_never_replaces_a_rejected_choice():
    args = panel()
    selected, _ = roles.decisions(*args)
    np.testing.assert_array_equal(np.flatnonzero(selected["old_one"]), [0, 8])
    np.testing.assert_array_equal(np.flatnonzero(selected["roles"]), [1, 8])
    np.testing.assert_array_equal(selected["roles_memory"], selected["roles"])
    args[7][1] = 0.75
    args[8][6] = 1.001
    filtered, extra = roles.decisions(*args)
    assert extra["role_unfamiliar"][8]
    assert extra["role_mixed"][1] > 0.25
    assert not filtered["roles_memory"].any()
    np.testing.assert_array_equal(filtered["roles"], selected["roles"])


@pytest.mark.parametrize("mode", ["forced", "context", "risk", "reorder"])
def test_parent_guard_or_alignment_rejects_invalid_selection(mode):
    args = panel()
    if mode == "forced":
        args[2][1] = -500.0
    if mode == "context":
        args[0][2] = True
    if mode == "risk":
        args[4][1] = 0.61
    if mode == "reorder":
        args[7] = args[7][:-1]
    error = {
        "forced": "guard or original eligibility mismatch",
        "context": "invalid opportunity or context",
        "risk": "invalid opportunity or context",
        "reorder": "bad decision input",
    }[mode]
    with pytest.raises(ValueError, match=error):
        roles.decisions(*args)
