"""Synthetic checks for relay scoring and preservation of the parent schedule."""

import numpy as np
import pytest

from scripts.spot_relay_policy import rerank, utility

HOUR_MS = 3_600_000


def test_utility_penalizes_only_adverse_excursion_beyond_the_final_loss():
    gross = np.array([40.0, -40.0, -40.0, 0.0, 10.0, -10.0, -9_999.0, 0.0])
    adverse = np.array([12.0, 40.0, 60.0, 20.0, 0.0, 10.0 - 5e-8, 9_999.0, 0.0])

    np.testing.assert_allclose(
        utility(gross, adverse), [37.0, -40.0, -45.0, -5.0, 10.0, -10.0, -9_999.0, 0.0]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gross", np.zeros(7)),
        ("adverse", np.zeros((1, 8))),
        ("adverse", np.zeros(16)),
    ],
)
def test_utility_refuses_invalid_shape(field, value):
    data = {"gross": np.zeros(8), "adverse": np.zeros(8)}
    data[field] = value
    with pytest.raises(ValueError):
        utility(**data)


@pytest.mark.parametrize(
    ("gross_bp", "adverse_bp"),
    [
        (-10_000.0, 9_999.0),
        (np.nan, 0.0),
        (0.0, np.inf),
        (0.0, 10_000.0),
        (-10.0, 9.99),
    ],
)
def test_utility_refuses_invalid_values(gross_bp, adverse_bp):
    gross = np.zeros(8)
    adverse = np.zeros_like(gross)
    gross[0], adverse[0] = gross_bp, adverse_bp
    with pytest.raises(ValueError):
        utility(gross, adverse)


@pytest.fixture
def panel():
    stamps = np.array([0, 4, 12, 24, 36], dtype=np.int64) * HOUR_MS
    parent = np.zeros((len(stamps), 8), dtype=bool)
    parent[[0, 2, 3], [1, 5, 6]] = True
    allowed = parent.copy()
    allowed[0, 3] = allowed[1, 7] = allowed[2, 1] = True
    ranking = np.zeros(parent.shape)
    ranking[0, 3] = ranking[1, 7] = 30.0
    ranking[2, [1, 5]] = 20.0
    ranking[:, [2, 4]] = 100.0
    ranking[4, 3] = 1_000.0
    return stamps, parent, allowed, ranking


def test_rerank_keeps_parent_times_and_uses_eligible_leader_with_stable_ties(panel):
    stamps, parent, allowed, ranking = panel

    chosen = rerank(stamps, parent, allowed, ranking)

    assert chosen.dtype == np.bool_
    assert chosen.shape == parent.shape
    np.testing.assert_array_equal(chosen.any(axis=1), parent.any(axis=1))
    np.testing.assert_array_equal(np.argwhere(chosen), [[0, 3], [2, 1], [3, 6]])
    assert not (chosen & ~allowed).any()


@pytest.mark.parametrize(
    "invalid",
    [
        "off_grid_time",
        "overlapping_parent_times",
        "two_parent_choices",
        "ineligible_parent",
        "context_eligibility",
        "parent_shape",
        "allowed_shape",
        "ranking_shape",
        "parent_dtype",
        "allowed_dtype",
        "ranking_nan",
        "ranking_inf",
        "ranking_dtype",
    ],
)
def test_rerank_refuses_invalid_panel(panel, invalid):
    stamps, parent, allowed, ranking = panel
    if invalid == "off_grid_time":
        stamps[1] += 1
    elif invalid == "overlapping_parent_times":
        parent[1, 7] = True
    elif invalid == "two_parent_choices":
        parent[0, 3] = True
    elif invalid == "ineligible_parent":
        allowed[0, 1] = False
    elif invalid == "context_eligibility":
        allowed[0, 2] = True
    elif invalid == "parent_shape":
        parent = parent[:, :7]
    elif invalid == "allowed_shape":
        allowed = allowed[:-1]
    elif invalid == "ranking_shape":
        ranking = ranking.ravel()
    elif invalid == "parent_dtype":
        parent = parent.astype(int)
    elif invalid == "allowed_dtype":
        allowed = allowed.astype(int)
    elif invalid == "ranking_nan":
        ranking[0, 1] = np.nan
    elif invalid == "ranking_inf":
        ranking[0, 1] = np.inf
    elif invalid == "ranking_dtype":
        ranking = ranking.astype(str)

    with pytest.raises(ValueError):
        rerank(stamps, parent, allowed, ranking)
