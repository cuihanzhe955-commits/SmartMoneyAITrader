"""Synthetic causal alignment and calibration checks for severity learning."""

import numpy as np
import pytest

from scripts import spot_netprofit_train as economics
from scripts import spot_severity_data as data
from scripts import spot_severity_model as model

NORM = {"mean": [0] * 6, "std": [1] * 6}


def market(n):
    rng = np.random.default_rng(872)
    changes = rng.normal(0, 0.0002, (n, 8))
    bars = 100 * np.exp(np.cumsum(changes, axis=0))
    quote = rng.uniform(100, 500, (n, 8))
    tape = np.stack(
        (quote, quote * rng.uniform(0.2, 0.8, quote.shape), np.ones_like(quote)),
        axis=-1,
    )
    return bars, tape


@pytest.mark.parametrize("gaps", [False, True])
def test_only_training_expands_to_hourly_grid_and_omits_all_gap_blocks(gaps):
    bars, tape = market(5_100)
    bad_minutes = (2_067, 2_480) if gaps else ()
    if gaps:
        bars[bad_minutes[0], 6] = np.nan
        tape[bad_minutes[1], 1, 0] = np.nan
    hourly = [
        tick
        for tick in range(1_499, len(bars) - 241, 60)
        if not any(tick - 1440 <= bad <= tick + 241 for bad in bad_minutes)
    ]
    disjoint = [tick for tick in hourly if (tick + 1) % 240 == 0]

    fit = data.eligible_grid(bars, tape, training=True)
    later = data.eligible_grid(bars, tape, training=False)

    np.testing.assert_array_equal(fit, hourly)
    np.testing.assert_array_equal(later, disjoint)
    assert len(fit) > len(later) >= 2
    assert np.all(np.diff(later) >= 240)


def test_features_match_causal_prefix_and_ignore_forward_price_and_flow():
    bars, tape = market(3_050)
    idx = np.array([1_679, 1_919, 2_159, 2_399, 2_639])
    features, scale = data.features(bars, tape, idx, NORM)
    tick = idx[1]
    prefix, prefix_scale = data.features(
        bars[: tick + 1], tape[: tick + 1], idx[1:2], NORM
    )
    np.testing.assert_array_equal(prefix, features[8:16])
    np.testing.assert_array_equal(prefix_scale, scale[8:16])

    bars[tick + 1 :, 2] *= 1.07
    tape[tick + 1 :, :, 0] *= 2
    tape[tick + 1 :, :, 1] *= 0.5
    changed, changed_scale = data.features(bars, tape, idx, NORM)
    np.testing.assert_array_equal(changed[:16], features[:16])
    np.testing.assert_array_equal(changed_scale[:16], scale[:16])
    assert np.any(changed[16:] != features[16:])


def test_labels_use_next_close_and_exact_four_hour_exit_with_major_state():
    idx = np.array([1_499, 1_799, 2_099])
    bars = np.full((2_360, 8), 100.0)
    major_returns = [-100.0, 0.0, 140.0]
    expected = np.zeros((3, 8))
    expected[:, 2] = major_returns
    expected[:, 4] = major_returns
    expected[:, 0] = -250.0
    for tick, returns in zip(idx, expected):
        bars[tick] = 10
        bars[tick + 2, 1] = 96.5
        bars[tick + 241] = 100 * (1 + returns / 1e4)
        bars[tick + 242] = 60

    gross, adverse, drop, state = data.labeled(bars, idx)

    expected_draw = np.maximum(0, -expected)
    expected_draw[:, 1] = 350.0
    np.testing.assert_allclose(gross, expected.ravel(), atol=1e-9)
    np.testing.assert_allclose(adverse, expected_draw.ravel(), atol=1e-9)
    np.testing.assert_array_equal(drop, expected_draw.ravel() >= 50)
    np.testing.assert_array_equal(state, np.repeat([0, 1, 2], 8))
    labels = model.labels(gross, adverse, np.full(len(gross), 100.0), drop, state)
    np.testing.assert_array_equal(labels[:, 8], state)
    np.testing.assert_array_equal(labels[:, 4], expected_draw.ravel() >= 300)
    with pytest.raises(ValueError):
        data.labeled(bars[: idx[-1] + 241], idx)


def test_decode_softmax_mixture_magnitudes_and_threefold_tail_correction():
    logits = np.zeros((2, 3, 15))
    logits[:, :, :3] = np.log([1.0, 2.0, 1.0])
    logits[0, :, 3:6] = [-1.0, 0.5, 2.0]
    logits[1, :, 3:6] = [0.0, 1.5, 3.0]
    logits[:, :, 6:10] = np.log([1.0, 2.0, 3.0, 4.0])
    logits[:, :, 12] = np.log([4.0, 0.25, 4.0])
    logits[:, :, 13] = np.log([3.0, 3.0, 9.0])
    s = np.array([50.0, 125.0, 300.0])

    decoded = model.decode(logits, s)

    np.testing.assert_allclose(decoded["pred"], s)
    np.testing.assert_allclose(decoded["sd"], s / 2)
    for key, expected in (("bear", 0.25), ("neutral", 0.5), ("bull", 0.25)):
        np.testing.assert_allclose(decoded[key], expected)
    np.testing.assert_allclose(decoded["extreme"], [0.5, 0.2, 0.75])
    assert np.all(decoded["extreme"] <= decoded["loss"])
    for i, key in enumerate(("magnitude", "adverse", "q90", "excess"), start=2):
        np.testing.assert_allclose(decoded[key], np.log(i) * s)
    for key in ("up", "win", "loss", "extreme", "crash"):
        assert np.all((decoded[key] >= 0) & (decoded[key] <= 1))


def test_calibration_uses_independent_labels_and_adjusts_by_volatility_band():
    s = np.array([65.0, 99.0, 100.0, 170.0, 200.0, 240.0])
    pred = np.full(6, 100.0)
    residual = np.array([-0.2, -0.1, 0.3, 0.4, 0.6, 0.7])
    gross = pred + s * residual
    draw = np.array([0.0, 150.0, 301.0, 330.0, 450.0, 600.0])
    q90_residual = np.array([-2.0, -1.0, 0.0, 1.0, 1.0, 2.0])
    drop = draw >= 50
    state = np.array([0, 0, 0, 1, 2, 2])
    calibration = {
        "pred": pred,
        "loss": np.full(6, 0.5),
        "extreme": np.full(6, 0.1),
        "q90": draw - s * q90_residual,
        "magnitude": np.full(6, 100.0),
    }
    cal = model.calibrate(calibration, (None, s, gross, draw, drop, None, state))
    np.testing.assert_allclose(cal["market_prior"], [0.5, 1 / 6, 1 / 3])
    assert cal["tail_prior"] == pytest.approx(4 / 6)
    assert cal["q90_adjustment"] == pytest.approx(1.5)
    assert cal["magnitude_ratio"] == pytest.approx(gross.mean() / 100)
    assert [band["n"] for band in cal["bands"]] == [2, 2, 2]
    target = (4 + 256 * 0.1) / 262
    odds_ratio = (target / (1 - target)) / (0.1 / 0.9)
    assert cal["odds_shift"] == pytest.approx(np.log(odds_ratio))

    probe_s = np.array([99.0, 100.0, 199.0, 200.0])
    probe = {
        "pred": np.full(4, 18.0),
        "loss": np.array([0.0, 0.12, 0.5, 1.0]),
        "extreme": np.array([0.3, 0.2, 0.25, 0.1]),
        "q90": np.full(4, 10.0),
        "magnitude": np.full(4, 20.0),
    }
    saved = {key: value.copy() for key, value in probe.items()}
    adjusted = model.adjust(probe, probe_s, cal)
    shifts = np.array([-0.3, 0.7, 0.7, 1.3]) / 258
    np.testing.assert_allclose(adjusted["pred"], 18 + probe_s * shifts)
    expected_dip = np.clip(probe["loss"] + np.array([0.0, 1.0, 1.0, 1.0]) / 258, 0, 1)
    shifted_odds = odds_ratio * probe["extreme"] / (1 - probe["extreme"])
    np.testing.assert_allclose(adjusted["loss"], expected_dip)
    np.testing.assert_allclose(
        adjusted["extreme"], np.minimum(expected_dip, shifted_odds / (1 + shifted_odds))
    )
    np.testing.assert_allclose(adjusted["q90"], 10 + probe_s * 1.5)
    np.testing.assert_allclose(adjusted["magnitude"], 20 * gross.mean() / 100)
    for key, value in saved.items():
        np.testing.assert_array_equal(probe[key], value)


def test_role_cannot_enter_on_positive_gross_but_nonpositive_predicted_net():
    eligible = np.array([True, False, False, False, False, False, False, False])
    old = np.full(8, economics.BREAK_EVEN + 2)
    fresh = np.full(8, economics.BREAK_EVEN + 50)
    fresh[0] = economics.BREAK_EVEN - 3
    flag, gross, net = model.select(eligible, old, fresh, np.zeros(8))

    assert gross[0] > 0 and net[0] < 0
    assert np.all(net[1:] > 0)
    assert not flag.any()
