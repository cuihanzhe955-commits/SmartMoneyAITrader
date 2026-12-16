"""Synthetic checks for the weekly retraining diagnostic."""
from copy import deepcopy
from datetime import date, timedelta

import pytest

from scripts import check_weekly_retrain_value as retrain


def test_differences_and_error_table_weight_dates_equally():
    head = retrain.HEADS[0]
    empty = {name: {} for name in retrain.HEADS}
    first = retrain.differences(
        dict(empty, **{head: {"A": (3, 2)}}),
        dict(empty, **{head: {"A": (1, 99)}}),
        dict(empty, **{head: {"A": 1}}),
    )
    second = retrain.differences(
        dict(empty, **{head: {"A": (1, 0), "B": (4, 1), "C": (0, 2)}}),
        dict(empty, **{head: {"A": (1, 99), "B": (2, 99), "C": (2, 99)}}),
        dict(empty, **{head: {"A": 1, "B": 2, "C": 2}}),
    )

    assert first == {
        head: dict(n=1, errors={
            "ai": dict(mae=2, mse=4),
            "previous": dict(mae=0, mse=0),
            "flat": dict(mae=1, mse=1),
        }),
    }
    assert second[head]["n"] == 3
    assert second[head]["errors"]["ai"] == pytest.approx(dict(mae=4/3, mse=8/3))

    table = retrain.error_table([dict(errors=first), dict(errors={}), dict(errors=second)])
    assert (table[head]["dates"], table[head]["assets"]) == (2, 4)
    assert table[head]["ai"] == pytest.approx(dict(mae=5/3, mse=10/3))
    assert table[head]["previous"] == dict(mae=0, mse=0)
    assert table[head]["flat"] == pytest.approx(dict(mae=5/6, mse=5/6))
    for other in retrain.HEADS[1:]:
        assert table[other] == dict(dates=0, assets=0)


@pytest.mark.parametrize("mismatched_arm", ["current", "previous", "realized"])
def test_differences_rejects_changed_membership(mismatched_arm):
    rows = {name: {h: {} for h in retrain.HEADS}
            for name in ("current", "previous", "realized")}
    h = retrain.HEADS[0]
    for name, values in rows.items():
        values[h]["B" if name == mismatched_arm else "A"] = 1 if name == "realized" else (1, 0)

    with pytest.raises(ValueError, match="Changed forecast membership"):
        retrain.differences(rows["current"], rows["previous"], rows["realized"])


@pytest.fixture
def target_inputs():
    decision = date(2030, 1, 14)
    old_decision = decision - timedelta(days=7)
    cutoff = decision - timedelta(days=2)
    old = dict(
        decision=str(old_decision),
        model=dict(id="previous weights"),
        calibration=dict(allowed=True, last_observation=str(old_decision - timedelta(days=9))),
        forecasts=[dict(decision=str(old_decision), marker="stale observations")],
    )
    current = dict(
        decision=str(decision),
        model=dict(id="updated weights"),
        calibration=dict(allowed=False),
        forecasts=[dict(decision=str(decision), cutoff=str(cutoff), marker="updated observations",
                        targets=dict(ai=dict(A=80, B=120), half=dict(A=100, B=100)))],
    )
    rescored = [dict(decision=str(decision), cutoff=str(cutoff), marker="rescored observations",
                     targets=dict(confident=dict(A=120, B=80), half=dict(A=100, B=100)))]
    return object(), decision, old, current, rescored


def stub_target_pair(monkeypatch, inputs, reference_vote):
    panel, decision, old, current, rescored = inputs
    calls = []

    def predict(input_panel, model, decisions, available):
        assert input_panel is panel
        assert model is old["model"]
        assert decisions == [decision]
        assert available == decision - timedelta(days=2)
        calls.append("predict")
        return [rescored]

    def reference(version, input_panel, day):
        assert version is old
        assert input_panel is panel
        assert day == decision
        calls.append("reference")
        return [row["targets"][reference_vote] for row in rescored]

    def observations(pack):
        calls.append("observations")
        return pack["model"]["id"], [row["marker"] for row in pack["forecasts"]]

    monkeypatch.setattr(retrain, "predict_days", predict)
    monkeypatch.setattr(retrain, "_reference", reference)
    monkeypatch.setattr(retrain, "observations", observations)
    return calls


@pytest.mark.parametrize(("old_allowed", "vote", "expected_previous"), [
    (True, "confident", dict(A=120, B=80)),
    (False, "half", dict(A=100, B=100)),
])
def test_target_pair_rescores_old_weights_with_prior_gate(
    monkeypatch, target_inputs, old_allowed, vote, expected_previous,
):
    panel, _, old, current, rescored = target_inputs
    old["calibration"]["allowed"] = old_allowed
    current["calibration"]["allowed"] = not old_allowed
    snapshot = deepcopy((old, current, rescored))
    calls = stub_target_pair(monkeypatch, target_inputs, vote)

    book, new, previous = retrain.target_pair(panel, old, current)

    assert calls == ["predict", "reference", "observations", "observations"]
    assert book["forecasts"][0]["targets"] == dict(
        current["forecasts"][0]["targets"], previous=expected_previous,
    )
    assert new == ("updated weights", ["updated observations"])
    assert previous == ("previous weights", ["rescored observations"])
    assert (old, current, rescored) == snapshot


@pytest.mark.parametrize(("case", "message", "reaches_predictions"), [
    ("non_adjacent_versions", "Non-adjacent versions", False),
    ("late_calibration", "Previous calibration was unavailable", False),
    ("misaligned_decision", "Incomparable decision", True),
    ("late_feature_cutoff", "Incomparable decision", True),
    ("changed_universe", "Incomparable decision", True),
    ("unequal_capital", "Unequal capital", True),
    ("wrong_reference_vote", "Incomparable decision", True),
])
def test_target_pair_rejects_incomparable_inputs(
    monkeypatch, target_inputs, case, message, reaches_predictions,
):
    panel, decision, old, current, rescored = target_inputs
    if case == "non_adjacent_versions":
        old["decision"] = str(decision - timedelta(days=14))
    elif case == "late_calibration":
        old["calibration"]["last_observation"] = str(decision - timedelta(days=15))
    elif case == "misaligned_decision":
        rescored[0]["decision"] = str(decision - timedelta(days=1))
    elif case == "late_feature_cutoff":
        rescored[0]["cutoff"] = str(decision - timedelta(days=1))
    elif case == "changed_universe":
        rescored[0]["targets"]["half"] = dict(A=100, C=100)
    elif case == "unequal_capital":
        current["forecasts"][0]["targets"]["ai"]["A"] += 1

    vote = "half" if case == "wrong_reference_vote" else "confident"
    calls = stub_target_pair(monkeypatch, target_inputs, vote)
    with pytest.raises(ValueError, match=message):
        retrain.target_pair(panel, old, current)
    assert calls == (["predict", "reference"] if reaches_predictions else [])


def test_paired_week_rejects_wrong_parent_before_replay(monkeypatch):
    def unexpected_target_pair(*args):
        pytest.fail("A mismatched parent reached target pairing")

    monkeypatch.setattr(retrain, "target_pair", unexpected_target_pair)
    with pytest.raises(ValueError, match="Mismatched prior weights"):
        retrain.paired_week(None, "current", {"previous": "other"}, "prior", None, None, 0)


@pytest.fixture
def weekly_books():
    first = dict(valid=True, net=100, gross=114, fee=10, slippage=4, fills=2)
    second = dict(valid=True, net=-80, gross=-60, fee=15, slippage=5, fills=4)
    first["marks"] = [dict(high=10200, low=9950, nav=10100)]
    first["marks"] += [dict(high=10100, low=10100, nav=10100) for _ in range(6)]
    second["marks"] = [dict(high=10200, low=9700, nav=9920)]
    second["marks"] += [dict(high=9920, low=9920, nav=9920) for _ in range(6)]
    return [first, second]


def test_account_sums_fixed_ticket_weeks_and_carries_nav_into_drawdown(weekly_books):
    snapshot = deepcopy(weekly_books)
    result = retrain.account(weekly_books)

    assert result == pytest.approx(dict(
        net=20, gross=54, fee=25, slippage=9, fills=6,
        dd=100 * (1 - 9800 / 10300),
    ))
    assert weekly_books == snapshot


@pytest.mark.parametrize(("case", "message"), [
    ("missing_mark", "Incomplete execution"),
    ("invalid_book", "Incomplete execution"),
    ("wrong_closing_nav", "Unreconciled amounts"),
    ("unbalanced_costs", "Unreconciled amounts"),
])
def test_account_rejects_incomplete_or_unreconciled_weeks(weekly_books, case, message):
    week = weekly_books[1]
    if case == "missing_mark":
        week["marks"].pop(3)
    elif case == "invalid_book":
        week["valid"] = False
    elif case == "wrong_closing_nav":
        week["marks"][-1]["nav"] += 1
    else:
        week["fee"] += 1

    with pytest.raises(ValueError, match=message):
        retrain.account(weekly_books)
