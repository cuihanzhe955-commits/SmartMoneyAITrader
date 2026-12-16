"""Offline paired-model checks. No local archive, account or GPU needed."""

import numpy as np
import pytest

from scripts import spot_edge_model as old
from scripts import spot_patch_eval as evaluate
from scripts import spot_patch_features as f
from scripts import spot_patch_model as model


def test_gap_after_signal_only_removes_label():
    bars = np.ones((2210, 8))
    tape = np.ones((2210, 8, 3))
    t = 1679
    hourly, train = f.grids(bars, tape)
    assert t in hourly and t in train
    bars[t + 201, 1] = np.nan
    changed, labels = f.grids(bars, tape)
    assert t in changed and t not in labels
    tape[t - 1, 2] = np.nan
    assert t not in f.grids(bars, tape)[0]
    assert all((train + 1) % 240 == 0) and all(np.diff(train) >= 240)


def test_fit_normalization_is_not_reestimated_on_holdout():
    x = np.ones((8, 24, 6), dtype=np.float32)
    norm = {"mean": [0] * 6, "std": [2] * 6}
    y = f.normalize(x, norm)
    x[-1] *= 1e5
    z = f.normalize(x, norm)
    np.testing.assert_array_equal(y[:-1], z[:-1])
    assert np.all(z[-1] == 8)
    with pytest.raises(ValueError):
        f.normalize(x, dict(norm, std=[0] * 6))


def test_ensemble_averages_probabilities_and_clips_extremes():
    x = np.zeros((8, 4))
    x[:, 0] = 15
    x[:, 3] = 1
    result = model.decode([x, -x])
    for k in ("up", "win", "loss"):
        np.testing.assert_allclose(result[k], 0.5)
    np.testing.assert_array_equal(result["pred"], np.zeros(8))
    np.testing.assert_array_equal(result["sd"], np.full(8, 900))
    x[1, 0] = np.nan
    with pytest.raises(ValueError):
        model.decode([x])


def candidate():
    v = {
        "eligible": old.investible(8),
        "old_flag": old.investible(8),
        "old_pred": np.full(8, 80.0),
        "old_sd": np.zeros(8),
        "old_up": np.full(8, 0.9),
        "old_loss": np.ones(8),
    }
    v["old_flag"][7] = False
    raw = model.decode([np.zeros((8, 4))])
    raw["pred"][:] = [40.0, 10.0, 400.0, 60.0, 400.0, 120.0, 80.0, 300.0]
    return v, raw


@pytest.mark.parametrize("arm", evaluate.PAIR)
def test_cost_dip_and_parent_veto_are_enforced(arm):
    v, raw = candidate()
    evaluate.attach(v, arm, raw, -10.0)
    np.testing.assert_array_equal(v[arm + "_flag"], [False, False, False, True, False, True, True, False])
    assert 0 < v[arm + "_net"][0] < 12.5 * v[arm + "_loss"][0]
    assert v[arm + "_pred"][0] == 55
    assert v[arm + "_net"][1] < 0
    np.testing.assert_array_equal(v["old_pred"], np.full(8, 80.0))
    np.testing.assert_array_equal(v[arm + "_raw"], raw["pred"])


@pytest.mark.parametrize("defect", ["missing", "risk", "oversize", "foreign"])
def test_invalid_forecasts_fail_closed(defect):
    v, raw = candidate()
    if defect == "missing":
        raw["pred"][0] = np.nan
    if defect == "risk":
        raw["loss"][0] = 1.5
    if defect == "foreign":
        v["old_flag"][2] = True
    with pytest.raises((ValueError, RuntimeError)):
        evaluate.attach(v, "ssl", raw, 31 if defect == "oversize" else 0)
    assert "ssl_flag" not in v


def test_inferior_or_tied_mae_rejects_an_otherwise_successful_replay(monkeypatch):
    seen = []

    def verdict(monthly, total, coverage):
        seen.append(total)
        return {"passed": True, "failures": []}

    monkeypatch.setattr(evaluate.score, "assess", verdict)
    r = {"ssl": 12, "scratch": 11, "edge": 2, "old": 3}
    for mae in (2, 3, 4):
        diag = {"all": {"ssl": {"raw_mae": mae}, "scratch": {"raw_mae": 3}}}
        result = evaluate.assess({"x": r}, r, {}, diag)
        assert result["passed"] == (mae < 3)
        assert seen[-1] == {"edge": 12, "scratch": 11, "prior_edge": 2, "old": 3}
