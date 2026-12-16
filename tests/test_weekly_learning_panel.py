"""Offline weekly-panel checks using only synthetic, end-keyed daily candles."""
from dataclasses import replace
from datetime import date
from math import exp

import pytest

from scripts import weekly_learning_data as data
from scripts import weekly_learning_model as model
from scripts.weekly_budget_data import Candle
from scripts.weekly_rank_model import N


@pytest.fixture
def tape():
    first = data.FIRST - 87 * data.DAY
    return {
        symbol: {
            first + i * data.DAY: Candle(
                high=close * 1.01, low=close * 0.99, close=close,
                quote=6e6, trades=1000, opening=close,
            )
            for i in range((data.D0 + 9 * data.DAY - first).days + 1)
            for close in [100 * exp(rate * i)]
        }
        for symbol, rate in zip(("A", "B", "C", "D"), (0.001, 0.002, 0.003, 0.004), strict=True)
    }


def test_calibration_dates_and_fitting_embargo(tape, monkeypatch):
    panel = data.Panel(tape, [["A", "B"], ["C", "D"]])
    training, calibration = data.schedule(data.D0)
    assert calibration == [date(2022, 6, 19) + i * data.WEEK for i in range(26)]
    assert training[0] == data.FIRST
    assert training[-1] == date(2022, 5, 29)
    assert data.mature(training[-1]) <= calibration[0] - 9 * data.DAY
    assert data.mature(training[-1] + data.WEEK) > calibration[0] - 9 * data.DAY

    allowed_dates = []
    labeled = panel.labeled

    def record_label(d, available):
        allowed_dates.append((d, available))
        return labeled(d, available)

    monkeypatch.setattr(panel, "labeled", record_label)
    rows = panel.fitting_rows(data.D0)
    assert allowed_dates == [(d, date(2022, 6, 10)) for d in training]
    assert [d for d, _ in rows] == training
    assert all({s for s, _, _ in row} == set(tape) for _, row in rows)


def test_label_requires_d_plus_nine_even_when_cached(tape):
    d = data.D0
    panel = data.Panel(tape, [["A", "B"], ["C", "D"]])
    with pytest.raises(ValueError, match="Label not yet mature"):
        panel.labeled(d, d + 8 * data.DAY)
    assert data.mature(d) == d + 9 * data.DAY
    assert len(panel.labeled(d, d + 9 * data.DAY)) == 4
    with pytest.raises(ValueError, match="Label not yet mature"):
        panel.labeled(d, d + 8 * data.DAY)

    tape["A"].pop(d + 9 * data.DAY)
    with pytest.raises(ValueError, match="Label not yet mature"):
        data.Panel(tape, [["A", "B"], ["C", "D"]]).labeled(d, d + 9 * data.DAY)


def test_features_ignore_bars_after_cutoff(tape):
    d = data.D0
    cutoff = d - 2 * data.DAY
    groups = [["A", "B"], ["C", "D"]]
    panel = data.Panel(tape, groups)
    expected = panel.features(d, cutoff)
    assert [set(group) for group in expected] == [set(group) for group in groups]
    assert all(len(x) == 2 * N for group in expected for x, _ in group.values())
    with pytest.raises(ValueError, match="Forecast input has not arrived"):
        panel.features(d, cutoff - data.DAY)

    for bars in tape.values():
        for end in bars:
            if end > cutoff:
                bars[end] = Candle(high=1200, low=1, close=999, quote=1e9, trades=99000, opening=850)
    assert data.Panel(tape, groups).features(d, d + 9 * data.DAY) == expected


def test_targets_are_centered_within_each_group(tape):
    d = data.D0
    for symbol, exit_open, low in (("A", 110, 90), ("B", 130, 80), ("C", 70, 95), ("D", 90, 85)):
        bars = tape[symbol]
        for i in range(2, 9):
            end = d + i * data.DAY
            bars[end] = replace(bars[end], opening=100, low=low)
        exit_end = d + 9 * data.DAY
        bars[exit_end] = replace(bars[exit_end], opening=exit_open, low=1)

    rows = data.Panel(tape, [["B", "A"], ["D", "C"]]).labeled(d, d + 9 * data.DAY)
    expected = {
        "A": [0.10, 0.10, -0.10, -0.05, 0],
        "B": [0.30, 0.20, 0.10, 0.05, 1],
        "C": [-0.30, 0.05, -0.10, -0.05, 0],
        "D": [-0.10, 0.15, 0.10, 0.05, 1],
    }
    assert [s for s, _, _ in rows] == ["A", "B", "C", "D"]
    for symbol, _, target in rows:
        assert target == pytest.approx(expected[symbol])


@pytest.mark.parametrize("groups", [
    [["A", "B"], ["C"]],
    [["A", "B"], ["C", "D", "D"]],
    [["A", "B"], ["C", "Z"]],
])
def test_membership_must_match_tape_exactly(tape, groups):
    with pytest.raises(ValueError, match="Unexpected ticker membership"):
        data.Panel(tape, groups)


def test_cpu_and_invalid_device_do_not_query_telemetry(monkeypatch):
    def unexpected_telemetry():
        pytest.fail("Telemetry must not be queried")

    monkeypatch.setattr(model, "gpu_room", unexpected_telemetry)
    assert model.device_for("cpu") == ("cpu", "explicit CPU")
    with pytest.raises(ValueError, match="Unexpected compute device"):
        model.device_for("gpu")


def test_busy_gpu_raises_for_cuda_and_falls_back_for_auto(monkeypatch):
    note = "82 C | 91% | 1024 MiB free"
    monkeypatch.setattr(model, "gpu_room", lambda: (False, note))
    with pytest.raises(model.DeviceBusy) as error:
        model.device_for("cuda")
    assert str(error.value) == note
    assert model.device_for("auto") == ("cpu", note)
