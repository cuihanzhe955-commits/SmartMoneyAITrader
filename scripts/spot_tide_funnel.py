"""Explain where the frozen adaptive spot policy rejects forecast rows."""

import numpy as np

from scripts import spot_anchor_policy as anchor
from scripts import spot_peer_selection as selection
from scripts.spot_netprofit_train import BREAK_EVEN


def _counts(mask):
    by_time = mask.reshape(-1, 8)
    return {"rows": int(by_time.sum()), "times": int(by_time.any(1).sum())}


def summarize(v, stamps, discount):
    """Count eligible forecasts through risk, ranking, and the original holding clock."""
    pred = v["anchor_pred"] - discount.repeat(8)
    pick, net, margin, original, safe = anchor.select(v, pred, stamps)
    eligible = v["eligible"]
    up = eligible & (pred > 0)
    cost = up & (net > 0)
    reserve = cost & (margin > 0)
    approved = safe & (margin > 0)
    options = approved.reshape(-1, 8)
    traded = selection.choose(original, options, v["peer_rank"].reshape(-1, 8))

    # Compare vetoes only where the instrument is eligible and clears the reserve.
    veto_masks = {"role_unfamiliar": v["role_unfamiliar"]}
    for field in (
        "role_mixed",
        "tail_extreme",
        "fresh_extreme",
        "payoff_extreme",
        "swing_extreme",
        "anchor_extreme",
    ):
        veto_masks[field] = v[field] >= 0.25
    veto_count = np.stack(list(veto_masks.values())).sum(0)
    vetoes = {
        field: {
            "hit": int((reserve & veto).sum()),
            "alone": int((reserve & veto & (veto_count == 1)).sum()),
        }
        for field, veto in veto_masks.items()
    }

    steps = {
        "eligible": eligible,
        "up": up,
        "cost": cost,
        "reserve": reserve,
        "safe": approved,
        "pick": pick,
        "traded": traded,
    }
    return {
        "steps": {step: _counts(mask) for step, mask in steps.items()},
        "vetoes": vetoes,
        "break_even_bp": BREAK_EVEN,
        "multi": int(((options.sum(1) > 1) & traded.any(1)).sum()),
        "changed": int((traded & ~original).sum()),
    }
