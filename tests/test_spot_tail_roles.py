"""Synthetic regressions for the offline tail-role comparison."""

import numpy as np
import pytest

from scripts import spot_tail_roles as tail


def test_roles_rank_only_original_candidates_after_both_tail_penalties():
    flags = np.array(
        [
            [True, True, True, False],
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
            [False, False, False, False],
        ]
    )
    old_net = np.array(
        [
            [25.0, 20.0, 13.0, 99.0],
            [20.0, 19.0, 18.0, 0.0],
            [10.0, 0.0, 120.0, -3.0],
            [12.0, 12.0, 8.0, -1.0],
            [10.0, 20.0, 30.0, 40.0],
        ]
    )
    loss = np.array(
        [
            [0.8, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.8, 0.0, 0.0, 0.0],
            [0.2, 0.2, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ]
    )
    extreme = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.25, np.nextafter(0.25, 0.0), 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    excess = np.array(
        [
            [100.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 20.0],
        ]
    )
    inputs = (flags, old_net, loss, extreme, excess)
    snapshots = [value.copy() for value in inputs]

    old_one, roles, adjusted = tail.choose(*inputs)

    assert old_one.dtype == roles.dtype == np.dtype(bool)
    np.testing.assert_array_equal(
        old_one,
        [
            [True, False, False, False],
            [True, False, False, False],
            [True, False, False, False],
            [True, False, False, False],
            [False, False, False, False],
        ],
    )
    np.testing.assert_array_equal(
        roles,
        [
            [False, True, False, False],
            [False, True, False, False],
            [False, False, False, False],
            [True, False, False, False],
            [False, False, False, False],
        ],
    )
    np.testing.assert_allclose(
        adjusted,
        [
            [10.0, 17.0, 13.0, 99.0],
            [20.0, 19.0, 18.0, 0.0],
            [0.0, 0.0, 120.0, -3.0],
            [9.5, 9.5, 8.0, -1.0],
            [-2.5, 20.0, 30.0, 39.0],
        ],
    )
    for selection in (old_one, roles):
        assert np.all(selection.sum(axis=1) <= 1)
        assert not (selection & ~flags).any()
    for value, snapshot in zip(inputs, snapshots):
        np.testing.assert_array_equal(value, snapshot)


def test_zero_and_negative_scores_cannot_fill_an_available_slot():
    flags = np.ones((1, 2), dtype=bool)
    net = np.array([[0.0, -1.0]])
    zeros = np.zeros_like(net)

    old_one, roles, adjusted = tail.choose(flags, net, zeros, zeros, zeros)

    assert not old_one.any()
    assert not roles.any()
    np.testing.assert_array_equal(adjusted, net)


@pytest.mark.parametrize(
    ("index", "replacement"),
    [
        (0, np.ones((2, 2), dtype=int)),
        (0, np.ones(2, dtype=bool)),
        (1, np.zeros((2, 1))),
        (2, np.zeros((2, 2, 1))),
        (3, np.zeros(4)),
        (4, np.zeros((1, 2))),
    ],
)
def test_rejects_invalid_shape_and_flag_dtype(index, replacement):
    inputs = [np.ones((2, 2), dtype=bool), *(np.zeros((2, 2)) for _ in range(4))]
    inputs[index] = replacement

    with pytest.raises(ValueError):
        tail.choose(*inputs)


@pytest.mark.parametrize(
    ("index", "replacement"),
    [
        (1, np.nan),
        (2, np.inf),
        (3, -np.inf),
        (4, np.nan),
        (2, -0.01),
        (2, 1.01),
        (3, -0.01),
        (3, 1.01),
        (4, -0.01),
    ],
)
def test_rejects_invalid_numeric_values(index, replacement):
    inputs = [np.ones((2, 2), dtype=bool), *(np.zeros((2, 2)) for _ in range(4))]
    inputs[index][0, 0] = replacement

    with pytest.raises(ValueError):
        tail.choose(*inputs)
