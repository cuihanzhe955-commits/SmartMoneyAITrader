"""Exercise the frozen control interface without weights or archived data."""

import numpy as np
import pytest

from scripts import spot_severity_control as control


@pytest.fixture
def panel(monkeypatch):
    rng = np.random.default_rng(701)
    length = 2 * 1440 + 10
    bars = 20 * np.exp(np.cumsum(rng.normal(0, 0.0003, (length, 8)), axis=0))
    tape = np.broadcast_to([100.0, 30.0, 2.0], (length, 8, 3)).copy()
    library = {
        "t": np.arange(64, dtype=np.int64) * control.memory.DAY,
        "x": rng.normal(size=(64, 10)),
        "adverse": np.zeros(64),
    }
    state = control._State(
        (),
        (),
        {"mean": [0] * 6, "std": [1] * 6},
        tuple({"n": 1, "residual": 0, "drop": 0, "tail": 0} for _ in range(3)),
        library,
        100.0,
    )

    def legacy(_models, x, scale):
        pred = scale + 140 + x[:, 0]
        return {
            "pred": pred,
            "net": control.legacy.after_cost(pred, control.legacy.SLIP),
            "sd": np.zeros(len(x)),
            "up": np.ones(len(x)),
            "loss": np.full(len(x), 0.1),
            "flag": np.ones(len(x), dtype=bool),
        }

    def tail(_torch, _models, x, scale):
        logits = np.zeros((len(x), 10))
        logits[:, 2] = -2
        logits[:, 5] = x[:, 0, 6]
        return control.tail.m.decode([logits], scale)

    monkeypatch.setattr(control.legacy, "legacy_forecast", legacy)
    monkeypatch.setattr(control.tail.fit, "forecast", tail)
    return state, bars, tape


def test_prefix_matches_full_panel_without_reading_unclosed_bar(panel):
    state, bars, tape = panel
    idx = np.array([1679, 1919, len(bars) - 1])
    origin = 70 * control.memory.DAY
    expected = control.forecast(None, state, bars, tape, idx, origin_ms=origin)
    assert {"timestamp", "truth", "drop", "observed_adverse"}.isdisjoint(expected)
    assert all(v.shape == (24,) for v in expected.values())
    assert not expected["old_flag"].reshape(-1, 8)[:, [2, 4]].any()
    np.testing.assert_array_equal(expected["roles_memory_flag"], expected["roles_flag"])

    end = idx[0] + 1
    prefix = control.forecast(
        None, state, bars[:end], tape[:end], idx[:1], origin_ms=origin
    )
    bars[end:] = np.nan
    tape[end:] = np.nan
    poisoned = control.forecast(None, state, bars, tape, idx[:1], origin_ms=origin)
    for key, value in prefix.items():
        np.testing.assert_array_equal(value, poisoned[key])
        np.testing.assert_allclose(value, expected[key][:8], rtol=0, atol=1e-10)


def test_true_decision_time_guards_sealed_neighbors(panel):
    state, bars, tape = panel
    idx = np.array([1679])
    origin = int(state.library["t"][-1]) + (241 - int(idx[0]) - 1) * control.MINUTE
    with pytest.raises(ValueError, match="lookahead or bad query"):
        control.forecast(None, state, bars, tape, idx, origin_ms=origin)
    passed = control.forecast(
        None, state, bars, tape, idx, origin_ms=origin + control.MINUTE
    )
    assert passed["eligible"].sum() == 6


def test_comparison_requires_exact_decisions_and_neighbor_rates():
    with pytest.raises(ValueError, match="exact mismatch for roles_memory_flag"):
        control._compare(
            {"roles_memory_flag": np.array([True])},
            {"roles_memory_flag": np.array([False])},
            "fixture",
        )
    with pytest.raises(ValueError, match="exact mismatch for role_rate"):
        control._compare(
            {"role_rate": np.array([0.25])},
            {"role_rate": np.array([0.25 + 1e-12])},
            "fixture",
        )
