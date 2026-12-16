"""Synthetic regressions for the offline historical analogue."""

import numpy as np
import pytest

from scripts import spot_analogy as analogy

MINUTE = 60_000
DAY = 1_440 * MINUTE
LABEL_WINDOW = 241 * MINUTE


@pytest.fixture
def reference():
    rng = np.random.default_rng(523)
    dates = np.arange(18_000, 18_069)
    counts = 2 + dates % 2
    times = np.concatenate(
        [np.arange(count) * MINUTE + day * DAY for day, count in zip(dates, counts)]
    )
    features = rng.normal(size=(len(times), 10))
    features[:, -1] = 2
    return {"x": features, "t": times, "adverse": rng.uniform(0, 600, len(times))}


def test_design_uses_utc_dates_and_robust_feature_geometry(reference):
    features = reference["x"]
    times = reference["t"]
    q1, median, q3 = np.quantile(features, [0.25, 0.5, 0.75], axis=0)
    spread = np.maximum((q3 - q1) / 1.349, 0.1)
    counts = 2 + (np.arange(18_000, 18_069) % 2)
    normalized, actual_median, actual_spread, starts, actual_counts = analogy.design(
        features, times
    )

    np.testing.assert_allclose(actual_median, median)
    np.testing.assert_allclose(actual_spread, spread)
    np.testing.assert_allclose(
        normalized, np.clip((features - median) / spread, -10, 10)
    )
    np.testing.assert_array_equal(starts, np.r_[0, np.cumsum(counts[:-1])])
    np.testing.assert_array_equal(actual_counts, counts)


def test_query_agrees_with_brute_force_euclidean_nearest_from_each_utc_day(reference):
    queries = np.random.default_rng(814).normal(size=(5, 10))
    queries[0, -1] = 500
    dates = reference["t"] // DAY
    times = reference["t"][-1] + LABEL_WINDOW + np.arange(1, len(queries) + 1)
    q1, median, q3 = np.quantile(reference["x"], [0.25, 0.5, 0.75], axis=0)
    spread = np.maximum((q3 - q1) / 1.349, 0.1)
    normalized = np.clip((reference["x"] - median) / spread, -10, 10)
    actual = analogy.query(reference, queries, times, batch=2)

    for i, features in enumerate(queries):
        normalized_query = np.clip((features - median) / spread, -10, 10)
        distance = np.linalg.norm(normalized - normalized_query, axis=1)
        candidates = [
            min(np.flatnonzero(dates == day), key=lambda row: (distance[row], row))
            for day in np.unique(dates)
        ]
        expected = sorted(candidates, key=lambda row: (distance[row], dates[row]))[:64]
        np.testing.assert_array_equal(actual["neighbor"][i], expected)
        np.testing.assert_allclose(
            actual["distance"][i], distance[expected], atol=1e-12
        )
        assert actual["radius"][i] == pytest.approx(distance[expected[-1]])
        assert actual["frequency"][i] == np.mean(reference["adverse"][expected] >= 300)


def test_query_ties_use_earliest_row_and_day_and_respect_label_boundary(reference):
    reference["x"][:] = 0
    reference["adverse"][:] = 0
    dates = reference["t"] // DAY
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    boundary = 300 - 1e-9
    reference["adverse"][starts[:4]] = [
        300,
        boundary,
        np.nextafter(boundary, -np.inf),
        301,
    ]
    reference["adverse"][starts[4] + 1] = 301
    reference["adverse"][starts[64]] = 301
    time = np.array([int(reference["t"][-1]) + LABEL_WINDOW + 1])

    result = analogy.query(reference, np.zeros((1, 10)), time)

    np.testing.assert_array_equal(result["neighbor"][0], starts[:64])
    np.testing.assert_array_equal(result["distance"], np.zeros((1, 64)))
    assert result["radius"][0] == 0
    assert result["frequency"][0] == 3 / 64


@pytest.mark.parametrize("offset", [-LABEL_WINDOW - 1, -1, 0])
def test_query_cannot_use_future_or_not_yet_settled_labels(reference, offset):
    cutoff = int(reference["t"][-1]) + LABEL_WINDOW
    with pytest.raises(ValueError, match="lookahead or bad query"):
        analogy.query(reference, np.zeros((1, 10)), np.array([cutoff + offset]))


@pytest.mark.parametrize("timestamp", [np.inf, np.nan, 1.6e12])
def test_query_rejects_noninteger_times(reference, timestamp):
    with pytest.raises(ValueError, match="lookahead or bad query"):
        analogy.query(reference, np.zeros((1, 10)), np.array([timestamp]))


def test_design_rejects_reversed_unsigned_times_and_nonfinite_features(reference):
    times = reference["t"].astype(np.uint64)
    times[[0, 1]] = times[[1, 0]]
    with pytest.raises(ValueError, match="invalid reference chronology"):
        analogy.design(reference["x"], times)
    reference["x"][0, 0] = np.inf
    with pytest.raises(ValueError, match="invalid reference chronology"):
        analogy.design(reference["x"], reference["t"])


@pytest.mark.parametrize("label", [np.nan, np.inf, -1.0])
def test_query_rejects_invalid_adverse_labels(reference, label):
    reference["adverse"][0] = label
    time = np.array([int(reference["t"][-1]) + LABEL_WINDOW + 1])
    with pytest.raises(ValueError, match="invalid adverse data"):
        analogy.query(reference, np.zeros((1, 10)), time)


def test_decision_blends_risk_and_only_withholds_original_selections():
    p = np.array([0.24, 0.25, 0.65, 0.0, 0.0])
    neighbor = np.full(5, 0.25)
    limit = 2.0
    radius = np.array([limit, limit, 0.0, np.nextafter(limit, np.inf), 0.0])
    selected = np.array([True, True, True, True, False])

    probability, unknown, keep = analogy.decision(p, neighbor, radius, limit, selected)

    np.testing.assert_allclose(probability, [0.2425, 0.25, 0.55, 0.0625, 0.0625])
    np.testing.assert_array_equal(unknown, [False, False, False, True, False])
    np.testing.assert_array_equal(keep, [True, False, False, False, False])
    np.testing.assert_array_equal(selected, [True, True, True, True, False])
    _, _, keep_empty = analogy.decision(
        p, neighbor, radius, limit, np.zeros_like(selected)
    )
    assert not keep_empty.any()


@pytest.mark.parametrize(
    ("p", "neighbor", "radius", "limit"),
    [
        (np.nan, 0.0, 0.0, 1.0),
        (0.0, 1.01, 0.0, 1.0),
        (0.0, 0.0, -1.0, 1.0),
        (0.0, 0.0, 0.0, np.inf),
    ],
)
def test_decision_rejects_nonfinite_and_out_of_range_inputs(p, neighbor, radius, limit):
    with pytest.raises(ValueError, match="bad decision input"):
        analogy.decision(
            np.array([p]),
            np.array([neighbor]),
            np.array([radius]),
            limit,
            np.array([True]),
        )
