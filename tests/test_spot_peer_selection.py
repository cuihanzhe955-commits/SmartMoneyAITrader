import numpy as np
import pytest

from scripts.spot_peer_selection import choose

ASSET_COUNT = 8
CONTEXT_COLUMNS = (2, 4)
TRADE_COLUMNS = (0, 1, 3, 5, 6, 7)


def _inputs(row_count):
    original = np.zeros((row_count, ASSET_COUNT), dtype=bool)
    approved = np.zeros_like(original)
    rank = np.zeros(original.shape, dtype=np.float64)
    return original, approved, rank


def _reference_choice(original, approved, rank):
    expected = np.zeros_like(original)
    for row in range(len(original)):
        scheduled = np.flatnonzero(original[row])
        if scheduled.size == 0:
            continue
        candidates = [
            (float(rank[row, asset]), asset == scheduled[0], -asset)
            for asset in TRADE_COLUMNS
            if approved[row, asset]
        ]
        _, _, negative_asset = max(candidates)
        expected[row, -negative_asset] = True
    return expected


def test_choose_respects_schedule_risk_and_tie_breaks():
    original, approved, rank = _inputs(5)
    original[[0, 1, 2, 3], [3, 3, 7, 5]] = True
    approved[:, [0, 1, 3, 5, 7]] = True
    approved[3, :] = original[3, :]

    rank[:, CONTEXT_COLUMNS] = 1000
    rank[:, 6] = 500
    rank[0, [0, 3]] = [4, 2]
    rank[1, [0, 3]] = [4, 4]
    rank[2, [0, 1, 7]] = [4, 4, 2]
    rank[3, 5] = -3
    rank[4, 1] = 99

    expected = np.zeros_like(original)
    expected[[0, 1, 2, 3], [0, 3, 0, 5]] = True

    chosen = choose(original, approved, rank)

    assert chosen.dtype == np.dtype(bool)
    np.testing.assert_array_equal(chosen, expected)


def test_choose_matches_seeded_row_oracle_without_mutation_or_future_dependence():
    rng = np.random.default_rng(4317)
    original, approved, rank = _inputs(257)
    approved[:, TRADE_COLUMNS] = rng.random((len(original), len(TRADE_COLUMNS))) < 0.55
    rank[:] = rng.integers(-3, 4, size=rank.shape)
    scheduled_rows = np.flatnonzero(rng.random(len(original)) < 0.6)
    scheduled_assets = rng.choice(TRADE_COLUMNS, size=len(scheduled_rows))
    original[scheduled_rows, scheduled_assets] = True
    approved[scheduled_rows, scheduled_assets] = True
    snapshots = [array.copy() for array in (original, approved, rank)]

    chosen = choose(original, approved, rank)

    assert chosen.dtype == np.dtype(bool)
    np.testing.assert_array_equal(chosen, _reference_choice(original, approved, rank))
    for size in (0, 1, 29, 128, len(original) - 1):
        prefix = choose(original[:size], approved[:size], rank[:size])
        np.testing.assert_array_equal(prefix, chosen[:size])

    for array, snapshot in zip((original, approved, rank), snapshots):
        np.testing.assert_array_equal(array, snapshot)
        assert not np.shares_memory(chosen, array)


@pytest.mark.parametrize(
    ("argument", "replacement"),
    [
        (0, np.zeros(8, dtype=bool)),
        (1, np.zeros((1, 7), dtype=bool)),
        (2, np.zeros((2, 8), dtype=float)),
        (2, np.zeros((1, 8, 1), dtype=float)),
        (0, np.zeros((1, 8), dtype=np.int64)),
        (1, np.zeros((1, 8), dtype=np.int64)),
        (2, np.zeros((1, 8), dtype=object)),
        (2, np.zeros((1, 8), dtype=bool)),
        (2, np.zeros((1, 8), dtype=np.int64)),
    ],
    ids=[
        "one-dimensional-original",
        "wrong-universe-width",
        "row-count-mismatch",
        "extra-rank-dimension",
        "integer-original-mask",
        "integer-approved-mask",
        "object-rank",
        "boolean-rank",
        "integer-rank",
    ],
)
def test_choose_rejects_invalid_shape_or_dtype(argument, replacement):
    inputs = list(_inputs(1))
    inputs[argument] = replacement

    with pytest.raises(ValueError):
        choose(*inputs)


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_choose_rejects_nonfinite_rank_even_without_a_scheduled_trade(nonfinite):
    original, approved, rank = _inputs(1)
    rank[0, 7] = nonfinite

    with pytest.raises(ValueError):
        choose(original, approved, rank)


@pytest.mark.parametrize("context_column", CONTEXT_COLUMNS)
@pytest.mark.parametrize("scheduled", [False, True])
def test_choose_rejects_context_columns(context_column, scheduled):
    original, approved, rank = _inputs(1)
    original[0, context_column] = scheduled
    approved[0, context_column] = True

    with pytest.raises(ValueError):
        choose(original, approved, rank)


def test_choose_rejects_original_outside_approved():
    original, approved, rank = _inputs(1)
    original[0, 0] = True
    approved[0, 1] = True

    with pytest.raises(ValueError):
        choose(original, approved, rank)


def test_choose_rejects_multiple_original_assets_in_a_row():
    original, approved, rank = _inputs(1)
    original[0, [0, 1]] = True
    approved[0, [0, 1]] = True

    with pytest.raises(ValueError):
        choose(original, approved, rank)
