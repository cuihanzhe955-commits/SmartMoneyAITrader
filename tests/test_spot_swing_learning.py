"""Synthetic checks for the causal 12-hour spot swing study."""

import numpy as np
import pytest

from scripts import spot_swing_data as data
from scripts import spot_swing_model as model

NORM = {"mean": np.zeros(6), "std": np.ones(6)}
MINUTE_MS = 60_000
RECENT_ORIGIN = np.datetime64("2026-12-10T00:00", "ms").astype(np.int64)


def panel(minutes):
    rng = np.random.default_rng(315)
    deltas = rng.normal(0.0, 0.0002, (minutes, 8))
    bars = 100 * np.exp(np.cumsum(deltas, axis=0))
    quote = rng.uniform(100.0, 500.0, bars.shape)
    taker = quote * rng.uniform(0.2, 0.8, bars.shape)
    return bars, np.stack((quote, taker, np.ones_like(quote)), axis=-1)


def test_schedule_skips_overlapping_entries_and_allows_exact_release():
    stamps = RECENT_ORIGIN + np.array([0, 240, 480, 720, 960, 1_440]) * MINUTE_MS
    requested = np.zeros((6, 8), dtype=bool)
    requested[np.arange(6), [0, 1, 3, 5, 6, 7]] = True
    original = requested.copy()

    chosen = model.schedule(stamps, requested.ravel())

    expected = np.zeros_like(requested)
    expected[[0, 3, 5], [0, 5, 7]] = True
    np.testing.assert_array_equal(chosen, expected)
    np.testing.assert_array_equal(requested, original)
    assert not np.shares_memory(chosen, requested)


@pytest.mark.parametrize(
    "source,key",
    [
        ("raw", "extreme"),
        ("prior", "fresh_extreme"),
        ("prior", "payoff_extreme"),
        ("prior", "tail_extreme"),
        ("prior", "role_mixed"),
        ("prior", "role_unfamiliar"),
    ],
)
def test_each_risk_veto_blocks_the_preferred_candidate_without_mutating_prior(
    source, key
):
    prior = {
        "eligible": model.scope(8),
        "fresh_extreme": np.zeros(8),
        "tail_extreme": np.zeros(8),
        "role_mixed": np.zeros(8),
        "payoff_extreme": np.zeros(8),
        "tail_loss": np.zeros(8),
        "tail_excess": np.zeros(8),
        "role_unfamiliar": np.zeros(8, dtype=bool),
    }
    raw = {
        "pred": np.array([300.0, 200.0, 1_000.0, 0.0, 1_000.0, 0.0, 0.0, 0.0]),
        "loss": np.full(8, 0.5),
        "excess": np.zeros(8),
        "extreme": np.zeros(8),
    }
    risk = (raw if source == "raw" else prior)[key]
    risk[0] = False if key == "role_unfamiliar" else 0.249
    below, _, _ = model.rank(prior, raw)
    np.testing.assert_array_equal(np.flatnonzero(below), [0])

    risk[0] = True if key == "role_unfamiliar" else 0.25
    frozen_prior = {name: values.copy() for name, values in prior.items()}
    vetoed, _, _ = model.rank(prior, raw)
    np.testing.assert_array_equal(np.flatnonzero(vetoed), [1])
    for name, saved in frozen_prior.items():
        np.testing.assert_array_equal(prior[name], saved)


def test_features_match_prefix_until_closed_minute_and_ignore_future_data():
    bars, tape = panel(5_100)
    ticks = np.array([4_320, 4_560, 4_800])
    tick = ticks[1]
    features, scale = data.features(bars, tape, ticks, NORM, RECENT_ORIGIN)
    prefix, prefix_scale = data.features(
        bars[: tick + 1], tape[: tick + 1], ticks[1:2], NORM, RECENT_ORIGIN
    )

    assert features.shape == (24, 208)
    assert scale.shape == (24,)
    assert np.isfinite(features).all()
    assert (np.isfinite(scale) & (scale > 0)).all()
    np.testing.assert_array_equal(prefix, features[8:16])
    np.testing.assert_array_equal(prefix_scale, scale[8:16])

    bars[tick + 1 :] *= 1.04
    tape[tick + 1 :, :, :2] *= 2
    altered, altered_scale = data.features(bars, tape, ticks, NORM, RECENT_ORIGIN)
    np.testing.assert_array_equal(altered[:16], features[:16])
    np.testing.assert_array_equal(altered_scale[:16], scale[:16])
    assert np.any(altered[16:] != features[16:])


def test_features_use_the_earliest_close_in_the_full_72_hour_lookback():
    bars, tape = panel(4_321)
    with pytest.raises(ValueError, match="bad swing prefix"):
        data.features(bars, tape, [4_319], NORM, RECENT_ORIGIN)

    features, scale = data.features(bars, tape, [4_320], NORM, RECENT_ORIGIN)
    bars[0, 0] *= 1.02
    altered, altered_scale = data.features(bars, tape, [4_320], NORM, RECENT_ORIGIN)
    np.testing.assert_array_equal(altered[:, :144], features[:, :144])
    np.testing.assert_array_equal(altered_scale, scale)
    assert np.any(altered[0, 144:] != features[0, 144:])


def test_labels_measure_from_offset_one_through_offset_721():
    ticks = np.array([0, 800, 1_600])
    bars = np.full((2_323, 8), 105.0)
    expected_return = np.zeros((3, 8))
    expected_return[:, 0] = 200
    expected_return[:, 2] = [-200, 0, 300]
    expected_return[:, 4] = [-100, 0, 200]
    expected_return[:, 5] = -125
    for tick, returns in zip(ticks, expected_return, strict=True):
        bars[tick] = 1
        bars[tick + 1] = 100
        bars[tick + 200, [0, 1, 3]] = [94.0, 99.5, 99.51]
        bars[tick + 721] = 100 * (1 + returns / 1e4)
        bars[tick + 722] = 2

    gross, adverse, drop, regime = data.labels(bars, ticks)
    expected_adverse = np.maximum(-expected_return, 0)
    expected_adverse[:, [0, 1, 3]] = [600, 50, 49]
    np.testing.assert_allclose(gross, expected_return.ravel(), atol=1e-9)
    np.testing.assert_allclose(adverse, expected_adverse.ravel(), atol=1e-9)
    np.testing.assert_array_equal(drop, expected_adverse.ravel() >= 50)
    np.testing.assert_array_equal(regime, np.repeat([0, 1, 2], 8))

    scale = np.arange(50, 74, dtype=float)
    targets = model.labels(gross, adverse, scale, drop, regime)
    assert targets.shape == (24, 10)
    np.testing.assert_allclose(targets[:, 0], gross / scale)
    np.testing.assert_array_equal(targets[:, 8], scale)
    np.testing.assert_array_equal(targets[:, 9], regime)
    mixed = regime.copy()
    mixed[1] = 1
    with pytest.raises(ValueError, match="bad regime label"):
        model.labels(gross, adverse, scale, drop, mixed)

    with pytest.raises(ValueError, match="incomplete 12h label"):
        data.labels(bars[: ticks[-1] + 721], ticks)


@pytest.mark.parametrize("bad_price", [0.0, -1.0, np.nan, np.inf])
def test_labels_reject_invalid_prices_inside_the_outcome(bad_price):
    bars, _ = panel(725)
    bars[721, 7] = bad_price
    with pytest.raises(ValueError, match="invalid swing outcome"):
        data.labels(bars, [0])


def test_recent_grid_has_only_the_three_completed_dec14_utc_decisions():
    bars, tape = panel(7_200)
    ticks = data.grid(bars, tape, "recent")

    closes = (RECENT_ORIGIN + (ticks + 1) * MINUTE_MS).astype("datetime64[ms]")
    expected = np.array(
        ["2026-12-14T00:00", "2026-12-14T04:00", "2026-12-14T08:00"],
        dtype="datetime64[ms]",
    )
    np.testing.assert_array_equal(closes, expected)
    with pytest.raises(ValueError, match="incomplete study period"):
        data.grid(bars[:-1], tape[:-1], "recent")
    with pytest.raises(ValueError, match="invalid data panel"):
        data.grid(bars, tape[:-1], "recent")


@pytest.mark.parametrize("bad_input", ["first_lookback_close", "last_outcome_minute"])
def test_recent_grid_rejects_nonfinite_minutes_at_both_coverage_edges(bad_input):
    bars, tape = panel(7_200)
    if bad_input == "first_lookback_close":
        bars[5_759 - 4_320, 0] = np.nan
    else:
        tape[6_239 + 721, 7, 2] = np.inf
    with pytest.raises(ValueError, match="missing blind minutes"):
        data.grid(bars, tape, "recent")


def test_decode_keeps_direct_return_and_regime_offsets_distinct():
    scale = np.arange(50, 58, dtype=float)
    logits = np.zeros((2, 8, 11))
    logits[:, :, [0, 1]] = np.log(3.0)
    logits[0, :, 7] = -2.0
    logits[1, :, 7] = 4.0
    logits[0, :, 8:] = 1_000.0 + np.log([1.0, 2.0, 1.0])
    logits[1, :, 8:] = -1_000.0 + np.log([3.0, 1.0, 4.0])

    decoded = model.decode(logits, scale)

    conditional = (0.75 * np.log(4.0) - 0.25 * np.log(2.0)) * scale
    np.testing.assert_allclose(decoded["conditional"], conditional)
    np.testing.assert_allclose(decoded["direct"], scale)
    np.testing.assert_allclose(decoded["pred"], (conditional + scale) / 2)
    states = np.column_stack([decoded[key] for key in ("bear", "neutral", "bull")])
    assert states.shape == (8, 3)
    np.testing.assert_allclose(states, np.tile([5 / 16, 5 / 16, 3 / 8], (8, 1)))
    np.testing.assert_allclose(states.sum(axis=1), 1.0)
    assert all(np.isfinite(value).all() for value in decoded.values())


@pytest.mark.parametrize(
    "logit_shape,rows", [((8, 11), 8), ((2, 8, 10), 8), ((2, 7, 11), 7)]
)
def test_decode_rejects_malformed_logit_axes(logit_shape, rows):
    with pytest.raises(ValueError, match="invalid swing logits"):
        model.decode(np.zeros(logit_shape), np.ones(rows))


@pytest.mark.parametrize("column", [0, 7, 10])
def test_decode_rejects_nonfinite_logits_in_all_heads(column):
    logits = np.zeros((1, 8, 11))
    logits[0, 0, column] = np.nan
    with pytest.raises(ValueError, match="invalid swing logits"):
        model.decode(logits, np.ones(8))
