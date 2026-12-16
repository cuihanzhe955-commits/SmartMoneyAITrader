"""Chronological cuts and safety checks with no dependency on local market files."""

import copy

import numpy as np
import pytest

from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as model
from scripts import spot_calibrated_run as runner


def dates(monkeypatch):
    attrs = {
        "previous": ["2021-01"],
        "additional": ["2023-04"],
        "select": ["2023-11"],
        "calibration": ["2024-01"],
        "context_warmup": ["2025-09"],
        "holdout": ["2025-10"],
        "train_assets": ["A", "B", "BTC", "C", "ETH", "D", "E", "F"],
        "targets": ["G", "H", "I", "J", "K", "L"],
        "assets": ["G", "H", "BTC", "I", "ETH", "J", "K", "L"],
        "paired_pre": [1],
        "batch": 512,
        "permissions": {"trade": False},
        "costs": {"fee_bps_each": 10, "slip_bps_each": 15, "stress_slip_bps_each": 30},
    }
    attrs["history"] = {
        f"{s}-1m-{m}.zip": "unused" for s in attrs["train_assets"] for m in ["2023-04", "2023-11", "2024-01"]
    }
    original = copy.deepcopy({**attrs, "fit": attrs["previous"], "seeds": attrs["paired_pre"]})
    monkeypatch.setattr(cfg.old, "plan", lambda: original)
    cfg.validate(attrs)
    return attrs


@pytest.mark.parametrize("mode", ["overlap", "reverse", "missing", "cost", "permissions", "contaminate"])
def test_development_period_disjoint(monkeypatch, mode):
    p = dates(monkeypatch)
    if mode == "overlap":
        p["select"] = p["calibration"]
    elif mode == "reverse":
        p["select"], p["additional"] = p["additional"], p["select"]
    elif mode == "missing":
        p["history"].popitem()
    elif mode == "cost":
        p["costs"]["fee_bps_each"] = 0
    elif mode == "permissions":
        p["permissions"]["trade"] = True
    else:
        p["history"]["BTC-1m-2025-10.zip"] = "extra"
    with pytest.raises(ValueError):
        cfg.validate(p)


def test_late_price_cannot_change_earlier_feature_or_widen_input():
    bars = np.full((2380, 8), 100.0)
    tape = np.ones((2380, 8, 3))
    sample, unused, stats = cfg.sample(bars, tape, "2023-12", mask_train=False)
    assert unused is None and stats["labels"] >= 2
    bars[1680, 0] = 105.0
    bars[1681, 0] = 90.0
    bars[1920, 0] = 106.0
    tape[1680:] *= 4
    later, raw, _ = cfg.sample(bars, tape, "2023-12", mask_train=True)
    assert raw.shape[1:] == (24, 6)
    np.testing.assert_array_equal(sample[0][:8], later[0][:8])
    assert later[1][0] == pytest.approx((106 / 105 - 1) * 10000)
    assert later[2][0] and not sample[2][0]
    assert (np.diff(later[3][::8]) == 240 * 60000).all()
    bars[1679, 1] = np.nan
    with pytest.raises(ValueError):
        cfg.sample(bars, tape, "2023-12", mask_train=True)


def test_calibration_releases_old_bottleneck_but_does_not_force_entries():
    eligible = ~np.isin(np.arange(16) % 8, [2, 4])
    flag = np.arange(16) == 1
    v = {"eligible": eligible, "old_flag": flag}
    raw = {k: np.full(16, 0.5) for k in ("loss", "sd", "up", "win")}
    raw["pred"] = np.array([140, 120, 800, 100, 850, 100, 20, 0] + [70] * 8, dtype=float)
    model.attach(v, raw, {"slope": 0.5, "intercept": 0})
    assert np.flatnonzero(v["cal15_flag"]).tolist() == [0]
    assert np.flatnonzero(v["veto15_flag"]).tolist() == [1]
    assert np.flatnonzero(v["raw15_flag"]).tolist() == [0, 8]
    assert np.flatnonzero(v["old_flag"]).tolist() == [1]
    with pytest.raises(ValueError):
        model.attach(v, raw, {"slope": 1.01, "intercept": 0})


def test_epoch_score_includes_cost_and_drawdown():
    values = np.array([50.0, -1.0])
    raw = {"pred": values, "up": np.array([1.0, 0]), "win": np.array([1.0, 0]), "loss": np.zeros(2)}
    observed = model.assess_epoch(raw, values, np.array([True, False]))
    assert observed["score"] == pytest.approx(1.0)
    assert observed["brier"] == {"up": 0, "win": 0.5, "loss": 0.5}


def test_offline_only_except_public_archives():
    for action in runner.ACTIONS:
        payload = runner.command("python", action)[-1]
        assert ("sys.addaudithook(_offline)" in payload) == (action != "archives")
        assert "_worker(False)" in payload
    with pytest.raises(ValueError):
        runner.command("python", "demo")
