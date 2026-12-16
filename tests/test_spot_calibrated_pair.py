import numpy as np
import pytest

from scripts import spot_calibrated_confirmation as confirm
from scripts import spot_calibrated_pair as pair


def test_fixed_secondary_rule_and_arms_match_primary():
    n = 24
    eligible = ~np.isin(np.arange(n) % 8, [2, 4])
    old = (np.arange(n) % 8) == 6
    v = {"eligible": eligible, "old_flag": old}
    raw = {k: np.full(n, 0.3) for k in ("up", "loss", "sd", "win")}
    raw["pred"] = np.tile(np.array([80.0, 60.0, 1500.0, 120.0, 25.0, 50.0, 90.0, 60.0]), 3)
    coeff = {"slope": 0.6, "intercept": -5}
    pair.model.attach(v, raw, coeff)
    before = {k: x.copy() for k, x in v.items()}
    confirm.matched_arms(v, raw, coeff)
    for k, x in before.items():
        np.testing.assert_array_equal(v[k], x)
    for prefix, ref in (("random_raw15", "raw15"), ("random15", "cal15")):
        for field in ("flag", "pred", "net", "sd", "win", "up", "loss"):
            np.testing.assert_array_equal(v[prefix + "_" + field], v[ref + "_" + field])
    assert np.flatnonzero(v["random15_flag"]).tolist() == [3, 11, 19]


def test_concentration_distinguishes_best_asset_from_best_trade():
    rows = [
        {"arm": role, "asset": asset, "cashflows": {"base": {"net": value}, "stress": {"net": value - 0.2}}}
        for role, asset, value in [
            ("old", "A", 50.0),
            ("raw15", "A", 4.0),
            ("raw15", "A", 2.0),
            ("raw15", "B", -3.0),
        ]
    ]
    results = confirm.attribution(rows, "raw15")
    assert results["base"]["without_best_ticket"] == -1.0
    assert results["base"]["without_best_asset"] == -3.0
    assert results["stress"]["without_best_ticket"] == pytest.approx(-1.4)
    assert confirm.attribution(rows, "old")["base"]["without_best_ticket"] is None
    assert confirm.attribution(rows, "absent")["base"]["best_ticket"] is None


def test_new_month_disallows_even_one_missing_bar(monkeypatch):
    url = confirm.cfg.old.ds.archive.archive_url("BCHUSDT", "2026-03")
    files = {url: ("missing", "synthetic")}
    monkeypatch.setattr(confirm.archive, "_verify", lambda *_: None)
    monkeypatch.setattr(confirm.archive, "_load", lambda *_: None)
    monkeypatch.setattr(confirm.archive, "_spot", lambda *_: (np.array([1, np.nan]), np.ones((2, 3))))
    with pytest.raises(ValueError, match="missing minute"):
        confirm.read(files, "BCHUSDT", "2026-03")
    with pytest.raises(ValueError, match="unregistered"):
        confirm.read(files, "BCHUSDT", "2026-04")


def test_fixed_confirmation_does_not_enable_other_network_actions():
    assert "sys.addaudithook(_offline)" in confirm.command("python", "evaluate")[-1]
    assert "c.fetch()" in confirm.command("python", "fetch")[-1]
    with pytest.raises(ValueError):
        confirm.command("python", "anything_else")
