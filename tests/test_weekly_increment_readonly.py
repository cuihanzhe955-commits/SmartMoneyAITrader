from datetime import date

import pytest

from scripts import inspect_weekly_model_increment as review
from scripts.research_weekly_spot import Bar, DAY, simulate
from test_weekly_spot_audit import _audit, _complete, pilot


@pytest.mark.parametrize("status", ["WAITING", "OBSERVING", "DUE", "AWAITING_FINAL"])
def test_unverified_has_no_score_or_write(monkeypatch, tmp_path, status):
    monkeypatch.setattr(review, "ORIGINAL", tmp_path)
    monkeypatch.setattr(review, "audit_now", lambda root: dict(
        status=status, observed=0, required=6, next_utc="2025-01-06"))
    r = review.inspect()
    assert r["attribution"] is None and "official_primary_passed" not in r
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("trend", [-1, 1])
def test_rebuild_and_detect_tamper_without_observing(trend):
    start = date(2025, 1, 6)
    end = start + 42*DAY
    tape = {"S": {start+i*DAY:Bar(501+trend*i, 499+trend*i, 500+trend*i, 1e8, 5000)
                  for i in range(-90, 43)}}
    plan = dict(forward=dict(start=str(start), end=str(end), days=42),
                initial_usdt=10000, assets=["S"], fee_bps=10, slip_bps=dict(base=5, stress=15),
                decision_spacing_days=7, target_pct_per_asset=4, rebalance_band_pct=1,
                lag_days=2, min_daily_quote_usdt=1000000, max_participation_pct=.1)
    model = dict(mean=[0.]*5, scale=[1.]*5, weights=[-1.]+[0.]*5)
    rows = {a:{c:simulate(tape, plan, model, start, end, a, c) for c in ("base","stress")}
            for a in ("rules","local_ml")}
    controls = dict(target_pct=2.5, prior=.5)
    report = review.explain(tape, plan, model, controls, rows)
    assert report["score"]["n"] == (5 if trend > 0 else 0)
    for case in report["cases"].values():
        assert case["accounts"]["local_ml"] == case["accounts"]["half"]
        assert (case["timing"] is None) == (trend < 0)
    rows["rules"]["stress"]["net_usdt"] += 1
    with pytest.raises(ValueError, match="arithmetic"):
        review.explain(tape, plan, model, controls, rows)


def test_final_report_audits_the_chain_and_cannot_change_recorded_outcome(pilot, monkeypatch):
    final, stamp = _complete(pilot)
    path = pilot.folder / "final.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setattr(review, "ORIGINAL", pilot.folder.parent)
    monkeypatch.setattr(review, "audit_now", lambda root: _audit(pilot, stamp))
    monkeypatch.setattr(review, "inputs", lambda: (None, pilot.plan, pilot.model, None))
    monkeypatch.setattr(review, "training_control", lambda *_: dict(target_pct=2.5, prior=.5))
    monkeypatch.setattr(review.observer, "now", lambda: stamp)
    report = review.inspect()
    assert report["official_primary_passed"] == final["primary_passed"]
    assert report["official_model_increment"] == final["model_increment"]
    assert report["retrospective_controls_only"]
    assert set(report["attribution"]["cases"]) == {"base", "stress"}
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
