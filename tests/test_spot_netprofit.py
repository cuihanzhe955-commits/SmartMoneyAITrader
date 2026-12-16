"""Independent deterministic checks of labels, costs, isolation and portfolio decisions."""

from datetime import UTC, datetime

import numpy as np
import pytest

from scripts import spot_netprofit_data as data
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_run as run
from scripts import spot_netprofit_train as t
from scripts import spot_shadow_horizon_score as book


@pytest.mark.parametrize("gross", [-912.3, 0, 20, 50, 100, 1300])
@pytest.mark.parametrize("slip", [0.0015, 0.003])
def test_net_target_matches_marked_ledger_per_ticket(gross, slip):
    path = np.linspace(300.0, 300.0 * (1 + gross / 1e4), 241)[:, None]
    _, row = book.reprice(path, np.array([25.0]), slip)
    assert t.after_cost(gross, slip) * 25 / 10000 == pytest.approx(row["net"], abs=1e-10)


def test_cost_boundary_and_zero_allocation():
    assert t.after_cost(0.0, 0.0015) < 0 and 50 < t.BREAK_EVEN < 51
    assert t.after_cost(t.BREAK_EVEN, 0.0015) == pytest.approx(0, abs=1e-9)
    raw = np.zeros((9, 8, 5))
    out = t.decisions(raw, np.full(8, 100.0))
    assert not out["flag"].any() and np.allclose(out["pred"], 0.0)
    assert not (out["net"] > 0).any()


def test_entry_needs_edge_policy_up_and_agreement():
    y = np.ones((2, 6, 5))
    y[:, 1, 0] = 0.1
    y[:, 2, 1] = 0
    y[:, 3, 3] = 0
    y[0, 4, 0] = -1.0
    y[1, 4, 0] = 3.0
    out = t.decisions(y, np.full(6, 100.0))
    assert out["flag"].tolist() == [True, False, False, False, False, True]
    np.testing.assert_allclose(t.after_cost(out["pred"], 0.0015), out["net"], atol=1e-8)


@pytest.mark.parametrize("bad", [np.inf, np.nan, -np.inf])
def test_invalid_forecast_fails_closed(bad):
    raw = np.ones((2, 8, 5))
    raw[0, 0, 1] = bad
    with pytest.raises(ValueError):
        t.decisions(raw, np.full(8, 100.0))


def test_quiet_periods_cover_predictions_and_close_valuation():
    for hour in (10, 12, 14, 16, 20, 24, 28):
        anchor = datetime(2026, 12, 14, tzinfo=UTC).timestamp() + hour * 3600
        assert data.quiet_seconds(anchor - 121) == 0
        assert data.quiet_seconds(anchor - 120) == 300
        assert data.quiet_seconds(anchor + 60) == 120
        assert data.quiet_seconds(anchor + 180) == 0


def test_a_future_checkpoint_never_becomes_an_early_comparator():
    with pytest.raises(ValueError, match="unauthorized"):
        ev.controls({}, "recent_fit", "primary")


def test_only_frozen_archives_allowed():
    p = {"fit": ["2023-04"], "primary": ["2024-01"], "recent_days": ["2026-12-01"]}
    reader = data.Public(p)
    for url in (
        "http://data.binance.vision/data/",
        "https://demo-api.binance.com/api/v3/order",
        data.archive.archive_url("BTCUSDT", "2024-02"),
        data.source_urls(p)[0] + "?a",
    ):
        with pytest.raises(ValueError, match="undeclared"):
            reader.read(url, 512)
    assert not reader.requests and len(reader.allow) == 48


def test_costed_report_over_synthetic_path_and_no_trade(monkeypatch):
    bars = np.exp(np.cumsum(np.random.default_rng(15).normal(0, 0.001, (2750, 8)), axis=0)) * 100

    def known(bundle, x, scale):
        n = len(x)
        pred = np.arange(n) % 8 * 11.0
        flag = pred > 60
        group = {
            "pred": pred,
            "up": np.full(n, 0.70),
            "loss": np.full(n, 0.2),
            "sd": np.zeros(n),
            "net": t.after_cost(pred, 0.0015),
            "flag": flag,
        }
        return {"net": group, "old": {**group, "flag": np.zeros(n, bool)}}

    monkeypatch.setattr(ev, "predict", known)
    monkeypatch.setattr(data, "yield_for_desk", lambda: None)
    batch = ev.batches(bars, "2024-01-01", None, list(data.ASSETS))
    r = ev.report(batch)
    assert r["old"]["books"]["signal"]["base"]["net"] is None
    assert r["net"]["audit"]["checked_tickets"] == 2 * len(batch[0])
    assert r["net"]["books"]["signal"]["base"]["net"] > r["net"]["books"]["signal"]["stress"]["net"]
    result = ev.gate({"2024-01": r}, r)
    assert not result["passed"] and not result["promotion"]
    report = {
        "timestamps": len(batch[0]),
        "labels": len(bars),
        "monthly": {"2024-01": r},
        "results": r,
        "gate": result,
    }
    summary = run.text_report(report, None)
    assert "未通过" in summary and "未验证" in summary and "未完成" in summary


def test_altered_cost_labels_rejected(monkeypatch):
    v = {
        "timestamp": np.full(8, 0),
        "truth": np.full(8, 100.0),
        "drop": np.zeros(8, bool),
        "net_flag": np.full(8, True),
        "net_net": np.full(8, 100.0),
        "net_pred": np.full(8, 100.0),
    }
    with pytest.raises(ValueError, match="cost units"):
        ev.report((np.array([0], dtype=np.int64), np.ones((1, 241, 8)), v, ("net",)))


def test_training_side_cannot_open_reserve_data():
    with pytest.raises(ValueError, match="wrong cohort"):
        data.months({"fit": ["2023-04"], "primary": ["2024-01"]}, "unused", "2024-01", "fit")
