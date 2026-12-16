"""Synthetic regression tests for the offline spot shadow data and model."""

from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import spot_shadow_data as data
from scripts import spot_shadow_train as train


BTC = "BTCUSDT"
ASSET = "ETHUSDT"
LAST_SLOT = 200


def tape_row(symbol, slot, mid, *, offset=1_000):
    timestamp = slot * data.MINUTE + offset
    return {
        "sym": symbol,
        "slot": slot,
        "time": timestamp,
        "event": timestamp - 10,
        "bid": mid - 0.25,
        "ask": mid + 0.25,
        "mid": mid,
        "x": json.dumps([1, 0.25, -0.5, 0.75, 0]),
        "src": "REST",
    }


def window_rows():
    first_slot = LAST_SLOT - data.WIDTH - 1
    rows = []
    for slot in range(first_slot, LAST_SLOT + 1):
        age = slot - first_slot
        rows.append(tape_row(ASSET, slot, 100 * np.exp(age * 0.001)))
        if slot < LAST_SLOT:
            rows.append(tape_row(BTC, slot, 200 * np.exp(age * 0.0005)))
    return rows


def scored_row(timestamp):
    return {
        "status": "scored",
        "time": timestamp,
        "future_event": timestamp + 300_000,
        "at": timestamp + 300_010,
        "future_bid": 100,
        "future_ask": 102,
        "mid": 100,
        "actual": 101 / 100 - 1,
    }


def synthetic_member(head_bias):
    member = {
        "input_layer.weight": np.zeros((1, 8)),
        "input_layer.bias": np.zeros(1),
        "head.weight": np.zeros((4, 1)),
        "head.bias": np.asarray(head_bias, dtype=float),
    }
    for index in range(len(train.DILATIONS)):
        member[f"blocks.{index}.weight"] = np.zeros((1, 2))
        member[f"blocks.{index}.bias"] = np.zeros(1)
    return member


def test_context_preserves_contiguous_features_in_time_order():
    rows = window_rows()
    first_feature_slot = LAST_SLOT - data.WIDTH + 1
    for row in rows:
        if row["sym"] == ASSET and row["slot"] == first_feature_slot:
            row["x"] = json.dumps([1, -0.25, 0.125, -0.75, 0])
    indexed = data.index_rows(rows, (ASSET, BTC))

    actual = data.context(indexed, ASSET, LAST_SLOT)

    assert actual.shape == (data.WIDTH, 8)
    expected = np.tile([1, 1, 0.5, 0.5, 0.25, -0.5, 0.75, 1], (data.WIDTH, 1))
    expected[0, 4:7] = [-0.25, 0.125, -0.75]
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_context_rejects_missing_slots_and_an_excessive_timestamp_gap():
    rows = window_rows()
    middle_slot = LAST_SLOT - data.WIDTH // 2

    for missing in ((ASSET, middle_slot), (BTC, middle_slot)):
        sparse = [row for row in rows if (row["sym"], row["slot"]) != missing]
        indexed = data.index_rows(sparse, (ASSET, BTC))
        assert data.context(indexed, ASSET, LAST_SLOT) is None

    delayed_rows = deepcopy(rows)
    delayed = next(row for row in delayed_rows if (row["sym"], row["slot"]) == (ASSET, LAST_SLOT))
    delayed["time"] += 50_000
    delayed["event"] += 50_000
    assert data.context(data.index_rows(delayed_rows, (ASSET, BTC)), ASSET, LAST_SLOT) is None


def test_context_uses_lagged_btc_without_mutating_inputs():
    rows = window_rows()
    original_rows = deepcopy(rows)
    indexed = data.index_rows(rows, (ASSET, BTC))
    original_index = deepcopy(indexed)
    baseline = data.context(indexed, ASSET, LAST_SLOT)
    assert rows == original_rows
    assert indexed == original_index

    current_or_future = [
        tape_row(BTC, LAST_SLOT, 9_000),
        tape_row(BTC, LAST_SLOT + 1, 500),
        tape_row(ASSET, LAST_SLOT + 1, 900),
    ]
    extended = data.index_rows(rows + current_or_future, (ASSET, BTC))
    np.testing.assert_array_equal(data.context(extended, ASSET, LAST_SLOT), baseline)

    lag_slot = LAST_SLOT - 1
    lag_index = deepcopy(indexed)
    lag_index[BTC, lag_slot]["mid"] *= np.exp(0.002)
    lagged = data.context(lag_index, ASSET, LAST_SLOT)
    np.testing.assert_array_equal(lagged[:-1], baseline[:-1])
    np.testing.assert_allclose(lagged[-1, :4], [1, 1, 2.5, -1.5], atol=1e-6)


def test_index_rows_rejects_malformed_quotes_and_duplicates():
    row = tape_row(ASSET, LAST_SLOT, 100)
    invalid = [
        ({"event": row["time"] + 1}, "stale source quote"),
        ({"event": row["time"] - 6_001}, "stale source quote"),
        ({"slot": LAST_SLOT + 1}, "stale source quote"),
        ({"mid": 99}, "invalid book"),
        ({"ask": np.inf, "mid": np.inf}, "invalid book"),
        ({"x": "[true, 0, 0, 0, 0]"}, "invalid tape feature"),
        ({"x": "[1, 0, 0, 0, 2]"}, "invalid tape feature"),
    ]
    for changes, message in invalid:
        with pytest.raises(ValueError, match=message):
            data.index_rows([row | changes], (ASSET, BTC))
    with pytest.raises(ValueError, match="duplicate or foreign tape row"):
        data.index_rows([row, row], (ASSET, BTC))


def test_phase_embargoes_labels_crossing_split_and_excludes_end_boundary():
    split = 1_000_000
    end = 2_000_000
    assert data.phase(scored_row(split - 300_011), split, end) == "adapt"
    assert data.phase(scored_row(split - 300_010), split, end) is None
    assert data.phase(scored_row(split - 1), split, end) is None
    assert data.phase(scored_row(split), split, end) == "calibration"
    assert data.phase(scored_row(end - 300_011), split, end) == "calibration"
    assert data.phase(scored_row(end - 300_010), split, end) is None
    assert data.phase({"status": "pending"}, split, end) is None


def test_phase_rejects_inconsistent_labels_and_horizon():
    row = scored_row(1_000_000)
    with pytest.raises(ValueError, match="outcome mismatch"):
        data.phase(row | {"actual": -row["actual"]}, 900_000, 2_000_000)
    with pytest.raises(ValueError, match="invalid forecast horizon"):
        data.phase(row | {"future_event": row["time"] + 299_999}, 900_000, 2_000_000)
    with pytest.raises(ValueError, match="invalid forecast horizon"):
        data.phase(row | {"at": row["time"] + 320_001}, 900_000, 2_000_000)


def test_numpy_forecast_retains_oldest_timestep_in_receptive_field():
    member = synthetic_member([0, 0, 0, 0])
    member["input_layer.weight"][0, 0] = 1
    member["head.weight"][0, 0] = 1
    for index in range(len(train.DILATIONS)):
        member[f"blocks.{index}.weight"][0, 1] = 1
    inputs = np.zeros((2, data.WIDTH, 8))
    inputs[1, 0, 0] = 2
    impulse = np.tanh(2)
    for _ in train.DILATIONS:
        impulse = np.tanh(impulse) / np.sqrt(2)

    scores = train.numpy_forward(member, inputs)

    expected = [[0, 0, 0, 0], [impulse, 0, 0, 0]]
    np.testing.assert_allclose(scores, expected, atol=1e-12)


def test_predict_returns_forecasts_and_point_spread_in_batch_order():
    quiet = synthetic_member([0, 0, 0, 0])
    strong = synthetic_member([8, np.log(3), 0, -np.log(3)])
    inputs = np.zeros((3, data.WIDTH, 8))
    inputs[1, :, 0] = 1
    inputs[2, :, 0] = 6
    expected_scale = np.array([5, np.sqrt(525), 120])

    forecasts, disagreement = train.predict([quiet, strong], inputs)

    assert forecasts.shape == (3, 4)
    assert disagreement.shape == (3,)
    np.testing.assert_allclose(forecasts[:, 0], 2.5 * expected_scale)
    np.testing.assert_allclose(forecasts[:, 1], 0.625)
    np.testing.assert_allclose(forecasts[:, 2], np.log(2) * expected_scale)
    np.testing.assert_allclose(forecasts[:, 3], 0.375)
    np.testing.assert_allclose(disagreement, 2.5 * expected_scale)


def test_predict_rejects_bad_shape_and_nonfinite_inputs():
    member = synthetic_member([0, 0, 0, 0])
    with pytest.raises(ValueError, match="invalid tensor"):
        train.predict([member], np.zeros((1, data.WIDTH - 1, 8)))
    inputs = np.zeros((1, data.WIDTH, 8))
    inputs[0, -1, 0] = np.nan
    with pytest.raises(ValueError, match="invalid tensor"):
        train.predict([member], inputs)


def test_calibration_picks_exact_grid_scale_and_reports_error_components():
    point = np.array([8.0, -8.0, 4.0, -4.0])
    truth = np.array([4.0, -4.0, 2.0, -2.0])

    scale, grid = train.choose_scale(point, truth)

    assert scale == 0.5
    assert [row["ratio"] for row in grid] == [0.25, 0.5, 0.75, 1.0]
    assert grid[0] == pytest.approx(
        {"ratio": 0.25, "mae_bp": 1.5, "mse_bp2": 2.5, "objective": 1.5 + 2.5 / 3}
    )
    assert grid[1] == {"ratio": 0.5, "mae_bp": 0, "mse_bp2": 0, "objective": 0}


def test_calibration_rejects_bad_pairs_and_breaks_ties_at_smallest_scale():
    with pytest.raises(ValueError, match="bad calibration"):
        train.choose_scale(np.ones((3, 1)), np.ones(3))
    with pytest.raises(ValueError, match="bad calibration"):
        train.choose_scale(np.array([2.0, 4.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="bad calibration"):
        train.choose_scale(np.array([2.0]), np.array([np.inf]))
    scale, grid = train.choose_scale(np.zeros(2), np.zeros(2))
    assert scale == 0.25
    assert [row["objective"] for row in grid] == [0, 0, 0, 0]
