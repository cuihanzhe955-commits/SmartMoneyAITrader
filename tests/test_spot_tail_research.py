"""No archives, GPU, credentials, accounts, external services or production data required."""

import numpy as np
import pytest

from scripts import spot_tail_data as d
from scripts import spot_tail_eval as evaluation
from scripts import spot_tail_model as m
from scripts import spot_tail_run as launcher


def test_splits_are_separate_and_calendar_is_new_for_targets():
    windows = d.ranges()
    combined = [month for months in windows.values() for month in months]
    assert combined == sorted(set(combined))
    assert {k: len(v) for k, v in windows.items()} == {
        "fit": 43,
        "select": 3,
        "calibrate": 6,
        "holdout": 6,
    }
    assert all("2026-04" <= month <= "2026-09" for month in windows["holdout"])
    assert not any("2025-10" <= mo <= "2026-03" for mo in combined)


def test_stride_order_and_future_changes_leave_prefix_unchanged():
    g = np.random.default_rng(76)
    prices = np.exp(np.cumsum(g.normal(0, 0.001, (2400, 8)), axis=0))
    tape = g.uniform(1, 2, (2400, 8, 3))
    tape[:, :, 1] *= 0.35
    idx = np.array([1679, 1919, 2159])
    norm = {"mean": [0] * 6, "std": [100] * 6}
    x, s = d.causal(prices, tape, idx, norm)
    prices[1680:] *= 2
    tape[1680:] *= 3
    changed, scale = d.causal(prices, tape, idx, norm)
    np.testing.assert_array_equal(x[:8], changed[:8])
    np.testing.assert_array_equal(s[:8], scale[:8])
    assert not np.array_equal(changed[8:], x[8:])


def test_labels_even_when_exit_recovers():
    p = np.full((242, 8), 100.0)
    p[63, 1] = 96
    p[-1, 1] = 101
    idx = np.array([0])
    gross, drop = d.pf.label(p, idx)
    y = m.labels(gross, m.adverse(p, idx), np.full(8, 100.0), drop)
    np.testing.assert_allclose(y[1], [1, 1, 1, 1, 1, 0, 4, 2], atol=1e-6)


def test_consistent_probabilities_and_conditional_not_marginal_loss():
    s = np.array([50.0, 150.0, 300.0])
    logits = np.zeros((3, 10))
    risk = m.decode([logits], s)
    np.testing.assert_allclose(risk["loss"], 0.5)
    np.testing.assert_allclose(risk["extreme"], 0.25)
    np.testing.assert_allclose(risk["downside"], s * np.log(2))
    np.testing.assert_allclose(risk["pred"], 0)
    with pytest.raises(ValueError):
        m.decode([logits[:, :9]], s)


def test_offset_does_not_collapse_spread_or_invent_positions():
    s = np.array([50.0, 50.0, 120.0, 120.0, 300.0, 300.0])
    raw = m.decode([np.zeros((6, 10))], s)
    raw["pred"] = np.arange(6, dtype=float)
    actual = raw["pred"] + np.array([0.0, 0.0, -5.0, -5.0, 4.0, 4.0])
    groups = m.calibrate(
        raw, actual, np.arange(6, dtype=float), np.zeros(6, dtype=bool), s
    )
    adjusted = m.adjust(raw, s, groups)
    np.testing.assert_allclose(np.diff(adjusted["pred"])[::2], 1.0)
    assert (adjusted["extreme"] <= adjusted["loss"]).all()
    assert np.all(adjusted["pred"] < 10)
    assert adjusted["pred"][2] < 2 and adjusted["pred"][4] > 4
    np.testing.assert_array_equal(raw["pred"], np.arange(6))


def test_veto_is_hard_even_for_largest_predicted_gain():
    x = np.full(8, 200.0)
    ok = np.ones(8, bool)
    ok[[2, 4]] = False
    assert not m.select(x, np.ones(8), np.full(8, 0.25), np.zeros(8), ok).any()
    ok[4] = True
    with pytest.raises(ValueError):
        m.select(x, np.ones(8), np.full(8, 0.01), np.zeros(8), ok)


def test_missing_bucket_and_nonfinite_calibration_fail_closed():
    s = np.array([50.0, 150.0, 150.0])
    raw = m.decode([np.zeros((3, 10))], s)
    with pytest.raises(ValueError):
        m.calibrate(raw, s, s, np.ones(3, bool), s)
    groups = [{"n": 1, "residual": np.nan, "drop": 0.0, "tail": 0.0}] * 3
    with pytest.raises(ValueError):
        m.adjust(raw, s, groups)


def test_block_unsealed_holdout_before_network(monkeypatch, tmp_path):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    monkeypatch.setattr(d, "plan", dict)
    monkeypatch.setattr(
        d.arch.ds, "Public", lambda *_: pytest.fail("network access before seal")
    )
    with pytest.raises(FileNotFoundError):
        d.fetch()


def test_worker_isolation():
    assert list(launcher.STAGES) == ["train", "fetch", "score", "verify"]
    for name in launcher.STAGES:
        script = launcher.command(name)[-1]
        assert ("sys.addaudithook(_offline)" in script) == (name != "fetch")
        assert "_worker(False)" in script
    with pytest.raises(KeyError):
        launcher.command("trade")


def test_paired_predictions_do_not_share_calibration_or_weights(monkeypatch):
    eligible = np.ones(8, dtype=bool)
    eligible[[2, 4]] = False

    def groups(bias):
        return [{"n": 10, "residual": bias, "drop": 0.0, "tail": 0.0} for _ in range(3)]

    spec = {
        "data": {"norm": {}},
        "calibration": {
            "groups": groups(-0.1),
            "affine": {"slope": 0.2, "intercept": 0.0},
        },
        "scratch_calibration": {"groups": groups(0.1)},
    }
    monkeypatch.setattr(
        d, "causal", lambda *_: (np.zeros((8, 24, 16)), np.full(8, 100.0))
    )

    def stub(_torch, nets, _x, s):
        assert nets in ([0, 1, 2], [3, 4, 5])
        return {
            "pred": np.full(8, 100.0 if nets[0] == 0 else 5.0),
            "sd": np.ones(8),
            "loss": np.full(8, 0.2),
            "extreme": np.full(8, 0.01),
            "excess": np.zeros(8),
        }

    monkeypatch.setattr(evaluation.fit, "forecast", stub)
    v = evaluation.predictions(None, list(range(6)), spec, None, None, None)
    np.testing.assert_array_equal(v["eligible"], eligible)
    np.testing.assert_allclose(v["tail_pred"], 90)
    np.testing.assert_allclose(v["tail_scratch_pred"], 15)
    np.testing.assert_allclose(v["tail_affine_pred"], 20)
    np.testing.assert_allclose(v["tail_raw_pred"], 100)
    assert v["tail_flag"].sum() == 1 and not v["tail_scratch_flag"].any()
    with pytest.raises(ValueError):
        evaluation.predictions(None, list(range(3)), spec, None, None, None)


def test_same_decision_time_guard_cannot_silently_allocate_context():
    allowed = np.zeros(8, dtype=bool)
    allowed[2] = True
    with pytest.raises(ValueError):
        m.select(np.full(8, 200.0), np.zeros(8), np.zeros(8), np.zeros(8), allowed)


def test_paired_supplement_cannot_change_time_or_use_private_data():
    p = {
        "holdout": d.PANEL,
        "assets": [
            "BCHUSDT",
            "BNBUSDT",
            "BTCUSDT",
            "DOTUSDT",
            "ETHUSDT",
            "LTCUSDT",
            "TRXUSDT",
            "UNIUSDT",
        ],
        "context_warmup": ["2026-03"],
    }
    files = d.archive_paths(p)
    assert len(files) == 62
    assert sum(f.parent == d.ROOT / "public" for f in files.values()) == 48
    assert all(
        u.startswith("https://data.binance.vision/data/")
        and u.endswith(".zip")
        and "?" not in u
        for u in files
    )
    assert not any("UNIUSDT-1m-2026-03" in u for u in files)
    assert all(
        "fundingRate" not in u or "BTCUSDT" in u or "ETHUSDT" in u for u in files
    )


def test_funnel_includes_tail_cash_outcome_and_detects_missing_eligible_trade():
    v = {"eligible": np.array([1, 1, 0, 1, 0, 1, 1, 1], bool), "truth": np.zeros(8)}
    for name in ("raw15", "cal15", *evaluation.DIAGNOSTICS, "tail"):
        m.attach(
            v,
            name,
            {
                "pred": np.zeros(8),
                "loss": np.ones(8),
                "extreme": np.zeros(8),
                "excess": np.zeros(8),
            },
        )
    assert evaluation.funnel(v)["tail"]["entries"] == 0
    v["tail_net"][0] = 100.0
    with pytest.raises(ValueError):
        evaluation.funnel(v)
