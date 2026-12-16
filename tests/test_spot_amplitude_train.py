"""Deterministic checks for amplitude calibration and offline archive sealing."""

import hashlib

import numpy as np
import pytest

from scripts import spot_amplitude_data as data
from scripts import spot_amplitude_train as train


def test_shrink_normalizes_observations_and_uses_point_energy_ridge():
    # x=(2, 1), y=(1, 2), so the adjusted coefficient is 4 / (1.25 * 5).
    result = train.shrink(np.array([20, 100]), np.array([10, 200]), np.array([10, 100]))
    assert result == pytest.approx(0.64)


@pytest.mark.parametrize(
    "point,actual,expected",
    [([10], [-10], 0), ([10], [50], 1), ([0], [50], 0), ([80], [500], 0.5), ([-80], [-500], 0.5)],
)
def test_shrink_bounds_coefficients_and_normalized_targets(point, actual, expected):
    assert train.shrink(np.array(point), np.array(actual), np.array([10])) == pytest.approx(expected)


@pytest.mark.parametrize(
    "point,actual,scale",
    [
        ([], [], []),
        ([[10]], [[10]], [[10]]),
        ([10, 20], [10], [10]),
        ([float("nan")], [10], [10]),
        ([10], [float("inf")], [10]),
        ([10], [10], [float("nan")]),
        ([10], [10], [4]),
        ([10], [10], [601]),
    ],
)
def test_shrink_rejects_invalid_inputs(point, actual, scale):
    with pytest.raises(ValueError, match="bad calibration"):
        train.shrink(np.array(point), np.array(actual), np.array(scale))


def test_forecast_four_arms_scale_mean_and_spread_and_recompute_entry(monkeypatch):
    matrix = np.zeros((3, 64))
    scale = np.array([10, 100, 50])
    old = tuple(map(np.array, ([100, 200, 100], [20, 10, 60], [0.8, 0.5, 0.9], [0.1, 0.2, 0.3])))
    new = tuple(map(np.array, ([200, 240, 120], [40, 20, 60], [0.9, 0.4, 0.8], [0.4, 0.5, 0.6])))
    calls = []

    def predict(net, features, row_scale):
        assert features is matrix and row_scale is scale
        calls.append(net)
        return {"reference": old, "candidate": new}[net]

    monkeypatch.setattr(train.old, "predict", predict)
    result = train.forecast(("reference", "candidate", {"old": 0.5, "new": 0.5}), matrix, scale)
    assert calls == ["reference", "candidate"]
    assert tuple(result) == train.ARMS
    for arm, outputs, factor, flags in [
        ("old", old, 1, [True, False, False]),
        ("old_cal", old, 0.5, [False, False, False]),
        ("new_raw", new, 1, [True, False, True]),
        ("new", new, 0.5, [True, False, False]),
    ]:
        for field, expected in zip(("pred", "sd", "up", "loss"), outputs):
            np.testing.assert_array_equal(
                result[arm][field], expected * factor if field in ("pred", "sd") else expected
            )
        np.testing.assert_array_equal(result[arm]["flag"], flags)


def test_forecast_zero_shrinkage_cannot_enter(monkeypatch):
    outputs = tuple(map(np.array, ([100], [10], [1], [0.1])))
    monkeypatch.setattr(train.old, "predict", lambda *_: outputs)
    result = train.forecast((None, None, {"old": 0, "new": 0}), np.zeros((1, 64)), np.array([20]))
    for raw_arm, calibrated_arm in (("old", "old_cal"), ("new_raw", "new")):
        assert result[raw_arm]["flag"].tolist() == [True]
        assert result[calibrated_arm]["flag"].tolist() == [False]
        assert result[calibrated_arm]["pred"].tolist() == [0]
        assert result[calibrated_arm]["sd"].tolist() == [0]


@pytest.mark.parametrize(
    "index,value",
    [(0, float("nan")), (1, float("inf")), (1, -1), (2, float("nan")), (2, 1.01), (3, float("nan"))],
)
def test_forecast_rejects_invalid_estimates(monkeypatch, index, value):
    outputs = [100, 10, 0.8, 0.1]
    outputs[index] = value
    monkeypatch.setattr(train.old, "predict", lambda *_: tuple(np.array([item]) for item in outputs))
    with pytest.raises(ValueError, match="invalid estimate"):
        train.forecast((None, None, {"old": 1, "new": 1}), np.zeros((1, 64)), np.array([20]))


@pytest.mark.parametrize("factor", [-0.01, 1.01, float("nan"), float("inf")])
def test_forecast_rejects_invalid_factors(monkeypatch, factor):
    outputs = tuple(map(np.array, ([100], [10], [0.8], [0.1])))
    monkeypatch.setattr(train.old, "predict", lambda *_: outputs)
    with pytest.raises(ValueError, match="invalid estimates"):
        train.forecast((None, None, {"old": 1, "new": factor}), np.zeros((1, 64)), np.array([20]))


def test_archive_rejects_changed_local_checksum_without_overwrite(tmp_path, monkeypatch):
    folder = tmp_path / "public"
    folder.mkdir()
    monkeypatch.setattr(data, "ROOT", tmp_path)
    filename = "BTCUSDT-1m-2000-01.zip"
    url = "https://archive.invalid/" + filename
    content = b"synthetic archive bytes"
    digest = hashlib.sha256(content).hexdigest()
    valid = f"{digest}  {filename}\n".encode()
    responses = {url + ".CHECKSUM": valid, url: content}
    monkeypatch.setattr(data.archive, "public", lambda location, _limit: responses[location])
    assert data._fetch_one(url) == {"url": url, "sha256": digest, "bytes": len(content)}

    checksum_file = folder / (filename + ".CHECKSUM")
    changed = f"{'0' * 64}  {filename}\n".encode()
    checksum_file.write_bytes(changed)
    responses.clear()
    with pytest.raises(ValueError, match="archive SHA256 mismatch"):
        data._fetch_one(url)
    assert (folder / filename).read_bytes() == content
    assert checksum_file.read_bytes() == changed
