"""No downloads, GPU or application databases required for this set."""

import numpy as np
import pytest

from scripts import spot_edge_data as data
from scripts import spot_edge_eval as score
from scripts import spot_edge_model as model
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr

SYMBOLS = ["BCHUSDT", "BNBUSDT", "BTCUSDT", "DOTUSDT", "ETHUSDT", "LTCUSDT", "TRXUSDT", "UNIUSDT"]


def batch():
    start = 1704153600000
    stamps = np.array([start, start + 7 * 86400000], np.int64)
    paths = np.full((2, 241, 8), 100.0)
    paths[0, 140, 0] = 89.0
    paths[0, -1, 0] = 103.0
    paths[1, -1, 7] = 99.0
    v = {
        "timestamp": stamps.repeat(8),
        "eligible": model.investible(16),
        "truth": ((paths[:, -1] / paths[:, 0] - 1) * 10000).ravel(),
        "drop": (paths[:, 1:].min(1) < 99.5).ravel(),
    }
    for name in ("old", "edge"):
        v[name + "_flag"] = np.zeros(16, bool)
        v[name + "_pred"] = np.full(16, 150.0)
        v[name + "_net"] = tr.after_cost(v[name + "_pred"], tr.SLIP)
        v[name + "_sd"] = np.full(16, 12.0)
        v[name + "_loss"] = np.full(16, 0.4)
        v[name + "_up"] = np.full(16, 0.6)
    v["edge_flag"][[0, 15]] = True
    return stamps, paths, v, ("old", "edge")


def test_new_symbols_matched_cash_and_week_removal():
    b = batch()
    rec = score.analyze(b, SYMBOLS)
    store.encode(rec)
    rows = list(score.tickets(b, SYMBOLS, "edge"))
    assert [r["asset"] for r in rows] == ["BCHUSDT", "UNIUSDT"]
    assert all(r["exit_ms"] - r["entry_ms"] == 14400000 for r in rows)
    assert rec["old"]["books"]["signal"]["base"]["net"] is None
    assert rec["edge"]["audit"] == {"checked_groups": 2, "checked_tickets": 2, "reconciled": True}
    for level in ["base", "stress"]:
        ledger = rec["edge"]["books"]["signal"][level]
        costs = rec["edge"]["costs"][level]
        assert ledger["net"] == pytest.approx(sum(r["cashflows"][level]["net"] for r in rows))
        assert costs["without_best_week"]["net"] == pytest.approx(rows[1]["cashflows"][level]["net"])
        assert ledger["drawdown_pct"] > 0.6
        assert rec["edge"]["books"]["basket"][level]["tickets"] == ledger["tickets"]
    gate = score.assess({"2024-01": rec}, rec, {"2024-01": {"coverage": 0.79}})
    assert not gate["passed"] and "2024-01:coverage" in gate["failures"]
    assert "base:without_best_week" in gate["failures"]


def test_anchors_never_in_performance_or_controls():
    first = batch()
    second = batch()
    second[1][:, 1:, [2, 4]] *= 5
    second[2]["truth"].reshape(-1, 8)[:, [2, 4]] = 40000
    assert score.analyze(first, SYMBOLS) == score.analyze(second, SYMBOLS)
    second[2]["edge_flag"][2] = True
    with pytest.raises(ValueError):
        score.analyze(second, SYMBOLS)


def test_delayed_path_is_causal_and_complete():
    t = np.array([1679, 1919])
    bars = np.ones((2161, 8))
    bars[1679] = 5
    bars[1680] = 2
    bars[1920] = 3
    stamps = (t + 1) * 60000
    v = {}
    marks = data.realize(bars, t, stamps, v)
    assert np.all(marks[0, 0] == 2)
    assert np.all(marks[1, 0] == 3)
    assert np.all(v["truth"][:8] == 5000)
    with pytest.raises(ValueError):
        data.realize(bars[:-1], t, stamps, {})
    with pytest.raises(ValueError):
        data.realize(bars, np.array([1679, 1918]), stamps, {})


def test_corrupt_tape_does_not_turn_into_a_fill():
    rows = np.array([[1704067200000, 1, 1, 1, 1, 1, 1704067259999, 10, 3, 1, 4, 0]], float)
    price, tape = data.candle(rows, "2024-01")
    assert price[0] == 1 and np.isnan(price[1])
    assert tape[0].tolist() == [10, 4, 3]
    rows[0, 10] = 12
    with pytest.raises(ValueError):
        data.candle(rows, "2024-01")


def test_no_invented_funding_rows_or_future_symbols():
    stamps = 1704067200000 + np.arange(93) * 8 * 3600000
    events = np.column_stack([stamps, np.full(93, 8), np.full(93, 0.0001)])
    assert data.funding(events, "2024-01").shape == (93, 2)
    with pytest.raises(ValueError):
        data.funding(events[1:], "2024-01")
    with pytest.raises(ValueError):
        score.analyze(batch(), SYMBOLS[::-1])


def test_portable_point_and_calibration_temporal_split():
    raw = np.zeros((2, 8, 6))
    raw[0, :, :3] = [1, 2, 1]
    pred = model.decode(raw, np.full(8, 100.0))
    np.testing.assert_allclose(pred["pred"], 100.0)
    np.testing.assert_allclose(pred["sd"], 100.0)
    y = {"stamp": np.repeat([1, 14_400_001], 8), "truth": np.full(16, 100.0)}
    estimate = {"pred": np.zeros(16)}
    assert model.correction(estimate, y, model.investible(16)) == pytest.approx(200 / 130)
    y["stamp"][-8:] -= 1
    with pytest.raises(ValueError):
        model.correction(estimate, y, model.investible(16))
