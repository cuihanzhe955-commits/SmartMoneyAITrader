"""Errors at the decision boundary must not inflate the research ledger."""

import numpy as np
import pytest

from scripts import spot_flow_data as data
from scripts import spot_flow_eval as evaluate
from scripts import spot_flow_train as ai
from scripts import spot_netprofit_train as tr


def test_no_flow_ablation_excludes_volume_and_funding_only():
    rng = np.random.default_rng(51)
    f = rng.normal(size=(40, data.DIM)).astype(np.float32)
    raw = f.copy()
    norm = ai.normalizer(f)
    assert len(ai.NO_FLOW) == 12
    price = ai.transform(f, norm, "price")
    same = f.copy()
    same[:, ai.NO_FLOW] += 3.0
    np.testing.assert_array_equal(price, ai.transform(same, norm, "price"))
    assert not np.array_equal(ai.transform(same, norm, "flow"), ai.transform(f, norm, "flow"))
    assert np.count_nonzero(price[:, ai.NO_FLOW]) == 0
    assert np.count_nonzero(price[:, -6:-3]) > 0
    np.testing.assert_array_equal(raw, f)


def test_conditional_return_uses_exact_two_sided_cost_once():
    scale = np.array([100.0, 250.0])
    raw = np.zeros((3, 2, 6))
    raw[:, :, 0] = 1.0
    raw[:, :, 1] = np.log(3.0)
    decoded = ai.decode(raw, scale)
    np.testing.assert_allclose(decoded["win"], 0.75)
    expected = 0.5 * (tr.after_cost(scale, tr.SLIP) + scale * 0.5 * np.log(2))
    np.testing.assert_allclose(tr.after_cost(decoded["pred"], tr.SLIP), expected)
    np.testing.assert_allclose(decoded["sd"], 0, atol=1e-12)


def test_bias_update_equal_weight_per_block_not_per_asset():
    y = np.array([80.0, 80.0, 80.0, -40.0, 500.0])
    r = {"old": np.array([1, 1, 1, 1, 0], bool), "truth": y, "stamp": np.array([0, 0, 0, 4, 8]) * data.HOUR}
    adjust = ai.correction(y * 0, r)
    assert adjust == {"blocks": 2, "rows": 4, "bias_bp": 40 / 130}
    r["truth"] = np.full(5, 5000.0)
    assert ai.correction(y * 0, r)["bias_bp"] == 30.0


def test_stress_and_dip_buffer_without_forcing_positions():
    old = np.array([True, True, True, True, False, True])
    raw = {
        "sd": np.ones(6),
        "pred": np.array([55.0, 85.0, 85.0, 250.0, 500.0, 140.0]),
        "up": np.full(6, 0.7),
        "win": np.array([0.6, 0.6, 0.6, 0.5, 0.9, 0.6]),
        "loss": np.array([0.0, 0.8, 0.1, 0.2, 0.2, 0.4]),
    }
    result = ai.decide(old, raw, 0.0)
    np.testing.assert_array_equal(result["flag"], [False, False, True, False, False, True])
    assert np.all(result["stress"][result["flag"]] > result["buffer"][result["flag"]])
    assert not ai.decide(old, {**raw, "pred": np.full(6, 20.0)}, 0.0)["flag"].any()
    with pytest.raises(ValueError):
        ai.decide(old, {**raw, "win": np.full(6, np.nan)}, 0.0)


def test_decision_excludes_invalid_shapes_and_mispriced_control():
    with pytest.raises(ValueError):
        ai.decode(np.zeros((1, 2, 6)), np.array([np.nan, 50.0]))
    with pytest.raises(ValueError):
        ai.transform(np.ones((1, 12)), {}, "bad")
    value = {
        "flow": {
            "books": {
                "signal": {
                    level: dict.fromkeys(["tickets", "groups", "fee", "gross", "slip", "net"], 0)
                    for level in ("base", "stress")
                }
            }
        }
    }
    evaluate.reconcile({"m": value}, value, ["flow"])
    import copy

    invalid = copy.deepcopy(value)
    invalid["flow"]["books"]["signal"]["base"]["fee"] = 0.01
    with pytest.raises(ValueError, match="monthly audit"):
        evaluate.reconcile({"m": value}, invalid, ["flow"])


def test_ineligible_labels_do_not_decrease_the_opportunity_weight():
    rows = {
        "truth": np.array([40.0, 60.0, -4000.0]),
        "drop": np.array([False, True, True]),
        "scale": np.full(3, 100.0),
        "old": np.array([True, False, True]),
    }
    y = ai.labels(rows)
    np.testing.assert_array_equal(y[:, 1], [0, 1, 0])
    np.testing.assert_array_equal(y[:, 4], [1, 1, 0])
    np.testing.assert_array_equal(y[:, -1], [4, 1, 4])
    assert y[2, 0] == -6 and y[2, 2] == -6


def test_block_outcomes_dont_enter_selector():
    v = {"old_flag": np.array([True, False]), "timestamp": np.zeros(2, dtype=int)}
    raw = {
        "sd": np.ones(2),
        "pred": np.full(2, 200.0),
        "up": np.ones(2),
        "win": np.ones(2),
        "loss": np.zeros(2),
    }
    before = ai.decide(v["old_flag"], raw, 0.0)
    for outcome in (-1000, 1000):
        v["truth"] = np.full(2, outcome)
        np.testing.assert_array_equal(ai.decide(v["old_flag"], raw, 0.0)["flag"], before["flag"])
