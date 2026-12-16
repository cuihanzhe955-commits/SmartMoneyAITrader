"""NumPy checks for grouped Tide labels, forecasts, and offline accounting."""

import numpy as np
import pytest

from scripts import spot_anchor_policy as anchor
from scripts import spot_netprofit_train as netprofit
from scripts import spot_peer_model as peer
from scripts import spot_swing_data as swing
from scripts import spot_swing_ledger as ledger
from scripts import spot_tide_model as tide

TARGETS = (0, 1, 3, 5, 6, 7)
CONTEXT = (2, 4)


@pytest.mark.parametrize(
    "gross_bp,base_win,stress_win",
    [(40.0, False, False), (65.0, True, False), (100.0, True, True)],
)
def test_label_cost_hurdles_and_fixed_base_cash_pnl(gross_bp, base_win, stress_win):
    stamps = np.array([1_767_225_600_000], dtype=np.int64)
    bars = np.full((722, 8), 100.0)
    bars[-1, 0] = 100.0 * (1 + gross_bp / 10_000)
    gross, *_ = swing.labels(bars, np.array([0]))
    labels = tide.labels(gross)
    assert gross[0] == pytest.approx(gross_bp)
    assert bool(labels[0, 0]) is base_win
    assert bool(labels[0, 2]) is stress_win
    assert labels[0, 3] == 1

    chosen = np.zeros((1, 8), dtype=bool)
    chosen[0, 0] = True
    path = bars[None, 1:, :]
    units = 25 / (100 * 1.001 * 1.0015)
    for slip in (0.0015, 0.003):
        book, (record,) = ledger.settle(stamps, path, chosen, slip)
        entry = 100 * (1 + slip) * 1.001
        exit_value = bars[-1, 0] * (1 - slip) * 0.999
        pnl = units * (exit_value - entry)
        hurdle_bp = 10_000 * (exit_value / entry - 1)
        cash_bp = 10_000 * pnl / 25

        assert record["units"] == pytest.approx(units)
        assert record["net"] == pytest.approx(pnl)
        assert book["net"] == pytest.approx(pnl)
        assert book["gross"] - book["fee"] - book["slip"] == pytest.approx(pnl)
        assert tide.after_cost(gross[0], slip) == pytest.approx(hurdle_bp, abs=1e-9)
        assert netprofit.after_cost(gross[0], slip) == pytest.approx(cash_bp, abs=1e-9)
        if slip == 0.0015:
            assert labels[0, 1] * 250 == pytest.approx(cash_bp)
            assert tide.before_cost(cash_bp) == pytest.approx(gross_bp)
        else:
            assert abs(hurdle_bp - cash_bp) > 0.01


def test_base_cost_transforms_round_trip_both_signs_without_caps():
    gross = np.array([-9_999.0, -2_000.0, 0.0, 45.0, 75.0, 5_000.0])
    net = np.array([-9_999.5, -800.0, 0.0, 49.0, 2_500.0])
    np.testing.assert_allclose(
        tide.before_cost(tide.after_cost(gross)), gross, atol=1e-10
    )
    np.testing.assert_allclose(tide.after_cost(tide.before_cost(net)), net, atol=1e-10)
    assert tide.before_cost(0.0) == pytest.approx(50.1252379, abs=1e-6)


def test_labels_cap_sizes_and_exclude_btc_eth_from_each_clock():
    assert tide.TARGETS == peer.TARGETS == ledger.TARGETS == anchor.TARGETS == TARGETS
    gross = np.repeat([1_800.0, -2_000.0], 8).reshape(2, 8)
    gross[0, CONTEXT] = -8_500
    gross[1, CONTEXT] = 9_000
    original = gross.copy()
    labels = tide.labels(gross.ravel()).reshape(2, 8, 6)
    assert labels.dtype == np.float32
    np.testing.assert_array_equal(
        labels[0, TARGETS], np.tile([1, 6, 1, 1, 1, 6], (6, 1))
    )
    np.testing.assert_array_equal(
        labels[1, TARGETS], np.tile([0, -6, 0, 0, 0, -6], (6, 1))
    )
    np.testing.assert_array_equal(labels[0, :, 4:], np.tile([1, 6], (8, 1)))
    np.testing.assert_array_equal(labels[1, :, 4:], np.tile([0, -6], (8, 1)))
    np.testing.assert_array_equal(tide.labels(gross[0]), labels[0])
    np.testing.assert_array_equal(gross, original)


def _direction(win, gain_bp, loss_bp):
    return (
        np.log(win / (1 - win)),
        np.log(np.expm1(gain_bp / 250)),
        np.log(np.expm1(loss_bp / 250)),
    )


def test_decode_uses_signed_seed_level_expectations_and_not_just_win_probability():
    logits = np.zeros((2, 8, 8))
    logits[0, :, :3] = _direction(0.8, 25, 1_000)
    logits[1, :, :3] = _direction(0.2, 500, 10)
    logits[:, :, 5:] = _direction(0.25, 100, 500)
    logits[0, :, 3:5] = np.log([1 / 3, 3])
    logits[1, :, 3:5] = np.log([1, 4])
    original = logits.copy()

    # A high probability of a small gain can have negative expected value.
    first = tide.decode(logits[:1])
    np.testing.assert_allclose(first["win"], 0.8)
    assert (first["pred"] < 0).all()

    net_by_seed = np.array([-180.0, 92.0])
    buy = 1.0015 * 1.001
    sell = 0.9985 * 0.999
    asset_by_seed = (10_000 + net_by_seed) * buy / sell - 10_000
    market = 0.25 * 100 - 0.75 * 500
    gross_by_seed = 0.75 * asset_by_seed + 0.25 * market
    forecast = tide.decode(logits)
    for name, expected in {
        "pred": gross_by_seed.mean(),
        "market": market,
        "market_up": 0.25,
        "asset": asset_by_seed.mean(),
        "sd": gross_by_seed.std(),
        "up": 0.775,
        "win": 0.5,
        "stress_win": 0.375,
    }.items():
        np.testing.assert_allclose(forecast[name], expected)
    np.testing.assert_array_equal(logits, original)


def test_decode_caps_both_signed_sizes_and_each_market_clock_is_independent():
    logits = np.zeros((2, 16, 8))
    for column in (0, 5):
        logits[:, :8, column] = 1_000
        logits[:, 8:, column] = -1_000
        logits[:, :, column + 1 : column + 3] = 1_000
    decoded = tide.decode(logits)
    np.testing.assert_array_equal(decoded["market"], np.repeat([1_500, -1_500], 8))
    np.testing.assert_array_equal(decoded["market_up"], np.repeat([1, 0], 8))
    for name, values in tide.decode(logits[:, :8]).items():
        np.testing.assert_array_equal(values, decoded[name][:8])

    for clock_start in (0, 8):
        for context_slot in CONTEXT:
            altered = logits.copy()
            altered[1, clock_start + context_slot, 7] -= 1
            with pytest.raises(ValueError, match="market head mismatch"):
                tide.decode(altered)


def test_assess_brier_mae_and_lower_selection_score_only_use_six_targets():
    gross = np.zeros((2, 8))
    gross[0, TARGETS] = [120, 60, -100, 20, 100, -180]
    gross[1, TARGETS] = [-120, -60, 100, -20, -100, 180]
    gross[0, CONTEXT] = -1000
    gross[1, CONTEXT] = 1000
    outcomes = {
        "market_up": np.repeat([[1], [0]], 6, axis=1),
        "win": [[1, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]],
        "stress_win": [[1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]],
        "up": [[1, 1, 0, 1, 1, 0], [0, 0, 1, 0, 0, 1]],
    }
    raw = {name: np.full((2, 8), 0.375) for name in outcomes}
    raw["market_up"][:] = [[0.75], [0.6]]
    raw["pred"] = gross + 25
    original = {name: values.copy() for name, values in raw.items()}
    original_gross = gross.copy()

    def assess(values, returns):
        return tide.assess(
            {key: array.ravel() for key, array in values.items()},
            (None, None, returns.ravel()),
        )

    actual = assess(raw, gross)
    errors = {
        name: np.mean((raw[name][:, TARGETS] - truth) ** 2)
        for name, truth in outcomes.items()
    }
    assert actual == pytest.approx(
        {
            "market_brier": errors["market_up"],
            "net_brier": errors["win"],
            "stress_brier": errors["stress_win"],
            "up_brier": errors["up"],
            "mae_bp": 25,
            "market_direction": 0.5,
            "timestamps": 2,
            "score": errors["market_up"]
            + errors["win"]
            + 0.35 * (errors["stress_win"] + errors["up"])
            + 0.10 * 25 / 250,
        }
    )

    changed = {name: values.copy() for name, values in raw.items()}
    for name in ("win", "stress_win", "up"):
        changed[name][:, CONTEXT] = 1
    changed["pred"][:, CONTEXT] = 100_000
    changed_gross = gross.copy()
    changed_gross[:, CONTEXT] = 5_000
    assert assess(changed, changed_gross) == actual
    changed["market_up"][:] = [[0.75], [0.4]]
    assert assess(changed, changed_gross)["score"] < actual["score"]
    for name, values in original.items():
        np.testing.assert_array_equal(raw[name], values)
    np.testing.assert_array_equal(gross, original_gross)


@pytest.mark.parametrize(
    "gross",
    [
        np.empty(0),
        np.zeros(7),
        np.zeros((1, 8)),
        np.array([np.nan] + [0.0] * 7),
        np.array([np.inf] + [0.0] * 7),
        np.array([-10_000.0] + [0.0] * 7),
    ],
)
def test_labels_reject_incomplete_or_impossible_returns(gross):
    with pytest.raises(ValueError, match="invalid gross returns"):
        tide.labels(gross)


@pytest.mark.parametrize("shape", [(8, 8), (0, 8, 8), (1, 0, 8), (1, 9, 8), (1, 8, 7)])
def test_decode_rejects_incomplete_groups_or_heads(shape):
    with pytest.raises(ValueError, match="invalid logits"):
        tide.decode(np.zeros(shape))


def test_decode_and_assess_reject_nonfinite_and_assess_checks_probability_bounds():
    logits = np.zeros((1, 8, 8))
    raw = tide.decode(logits)
    rows = (None, None, np.zeros(8))
    for name, invalid in (
        ("pred", np.zeros(16)),
        ("pred", np.full(8, np.inf)),
        ("win", np.full(8, -0.1)),
        ("stress_win", np.full(8, 1.1)),
    ):
        with pytest.raises(ValueError):
            tide.assess({**raw, name: invalid}, rows)
    logits[0, 2, 0] = np.nan
    with pytest.raises(ValueError, match="invalid logits"):
        tide.decode(logits)
