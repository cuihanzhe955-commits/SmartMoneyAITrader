import numpy as np
import pytest

from scripts import spot_edge_model as edge
from scripts import spot_netprofit_train as tr


def target_rows():
    return {
        "truth": np.array(
            [600, -600, 230, 0, 170, 1, -1, 400, 0, 60, -200, 15, -240, 2, -3, 380]
        ),
        "scale": np.tile([20, 40, 10, 50, 30, 100, 20, 120], 2).astype(float),
        "stamp": np.repeat([100, 200], 8),
        "drop": np.tile([True, False, False, True, False, False, True, False], 2),
    }


def predictions(gross):
    gross = np.asarray(gross, dtype=float)
    return {
        "pred": gross,
        "sd": np.zeros_like(gross),
        "up": np.full_like(gross, 0.80),
        "win": np.full_like(gross, 0.75),
        "loss": np.full_like(gross, 0.10),
    }


def test_targets_match_each_block_and_clip_each_scaled_column():
    rows = target_rows()
    gross = rows["truth"]
    scale = rows["scale"]
    # The market target averages slots 2 and 4 before applying each asset's scale.
    market = np.repeat([200.0, -220.0], 8)
    expected = np.column_stack(
        (
            np.clip(market / scale, -6, 6),
            np.clip((gross - market) / scale, -6, 6),
            np.clip(gross / scale, -6, 6),
            gross > 0,
            tr.after_cost(gross, tr.SLIP) > 0,
            rows["drop"],
        )
    )

    actual = edge.targets(rows)

    assert actual.shape == (16, 6)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "defect", ["split-block", "repeated-block", "missing-slot", "nonfinite"]
)
def test_targets_reject_malformed_rows(defect):
    rows = target_rows()
    if defect == "split-block":
        rows["stamp"][3] = 101
    elif defect == "repeated-block":
        rows["stamp"][8:] = 100
    elif defect == "missing-slot":
        rows = {key: values[:-1] for key, values in rows.items()}
    else:
        rows["scale"][0] = np.nan

    with pytest.raises(ValueError):
        edge.targets(rows)


def test_select_ranks_adjusted_stress_advantage_and_resets_each_block():
    raw = predictions(
        [350, 220, 400, 220, 410, 250, -20, -30, -20, 240, -20, -20, -20, -20, 210, -20]
    )
    bias = 10.0
    eligible = np.ones(16, dtype=bool)
    eligible[[2, 4, 10, 12]] = False
    adjusted = raw["pred"] + bias
    stress = tr.after_cost(adjusted, 2 * tr.SLIP)
    raw["sd"][0] = 4 * (stress[0] - 25)

    result = edge.select(raw, bias, eligible)

    np.testing.assert_allclose(result["pred"], adjusted)
    for key in ("sd", "up", "win", "loss"):
        np.testing.assert_array_equal(result[key], raw[key])
    np.testing.assert_array_equal(result["net"], tr.after_cost(adjusted, tr.SLIP))
    np.testing.assert_array_equal(result["stress"], stress)
    np.testing.assert_array_equal(
        result["buffer"], 12.5 * raw["loss"] + 0.25 * raw["sd"]
    )
    assert result["flag"].dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(result["flag"]), [1, 5, 9, 14])


def test_select_rejects_exact_thresholds_and_negative_advantage():
    raw = predictions([200, 200, 200, 200, -20, -20, -20, -20])
    raw["loss"][:] = 0
    raw["win"][0] = 0.5
    stress = tr.after_cost(raw["pred"], 2 * tr.SLIP)
    raw["sd"][1] = 4 * stress[1]
    raw["sd"][2] = 4 * (stress[2] + 1)

    result = edge.select(raw, 0.0, np.ones(8, dtype=bool))

    assert result["stress"][1] == result["buffer"][1]
    np.testing.assert_array_equal(np.flatnonzero(result["flag"]), [3])


@pytest.mark.parametrize(
    "defect", ["bias", "nonfinite", "missing-slot", "eligibility-size"]
)
def test_select_rejects_malformed_inputs(defect):
    raw = predictions(np.full(8, 250.0))
    eligible = np.ones(8, dtype=bool)
    bias = 0.0
    if defect == "bias":
        bias = 30.1
    elif defect == "nonfinite":
        raw["win"][0] = np.inf
    elif defect == "missing-slot":
        raw = {key: values[:-1] for key, values in raw.items()}
        eligible = eligible[:-1]
    else:
        eligible = eligible[:-1]

    with pytest.raises(ValueError):
        edge.select(raw, bias, eligible)
