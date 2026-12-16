from copy import deepcopy

import pytest

from scripts.spot_shadow_close import closed_result


def receipt(count):
    return {
        "complete": False,
        "eligibility": "DO_NOT_PROMOTE",
        "audit": {
            "eligible": 12,
            count: 0,
            "predictions": 12,
            "end": {"reason": "desk_unconfirmed"},
        },
        "pnl": None,
    }


@pytest.mark.parametrize("counter", ["unobserved", "unseen"])
def test_later_observations_only_change_counts_of_unobserved_rows(counter):
    before = receipt(counter)
    after = deepcopy(before)
    after["audit"][counter] += 3
    after["audit"]["eligible"] += 3
    assert closed_result(before, after, counter) == after
    assert before == receipt(counter)


@pytest.mark.parametrize(
    "field,value",
    [
        ("eligible", 13),
        ("eligible", 11),
        ("eligible", None),
        ("eligible", True),
        ("predictions", 15),
        ("end", {"reason": "elapsed"}),
        ("unseen", 1),
        ("unseen", -1),
        ("unseen", 0.0),
        ("unseen", False),
    ],
)
def test_closure_refuses_altered_evidence(field, value):
    before = receipt("unseen")
    after = deepcopy(before)
    after["audit"][field] = value
    with pytest.raises(ValueError):
        closed_result(before, after, "unseen")


@pytest.mark.parametrize(
    "key,value", [("complete", True), ("eligibility", "PROMOTE"), ("pnl", 0)]
)
def test_lost_observation_cannot_gain_a_score_or_execution_permission(key, value):
    before = receipt("unseen")
    after = dict(before, **{key: value})
    with pytest.raises(ValueError):
        closed_result(before, after, "unseen")
