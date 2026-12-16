from datetime import date
import inspect
import math
from types import SimpleNamespace
import pytest
from scripts import weekly_budget_risk as wbr
from scripts.research_weekly_spot import DAY


def _bars(start, count, step=1.003, quote=6e6):
    return {
        start + i * DAY: SimpleNamespace(
            opening=(p := 100.0 * (step ** i)) * 0.995, high=p * 1.01, low=p * 0.99, close=p, quote=quote
        )
        for i in range(count)
    }


def test_allocation_sum_rank_ties_and_lt2_eligibility():
    sig = {"A": {"eligible": True, "score": 0.1}, "B": {"eligible": True, "score": 0.5},
           "C": {"eligible": True, "score": 0.9}, "D": {"eligible": False, "score": 9.9}}
    ranked = wbr.allocation(sig, rank="score")
    assert ranked == {"A": 100.0, "B": 200.0, "C": 300.0, "D": 0.0}
    assert sum(ranked.values()) == 600.0
    assert wbr.allocation(sig) == {"A": 200.0, "B": 200.0, "C": 200.0, "D": 0.0}
    ties = {"A": {"eligible": True, "score": 0.4}, "B": {"eligible": True, "score": 0.4}, "C": {"eligible": False, "score": 1.0}}
    assert wbr.allocation(ties, rank="score") == {"A": 200.0, "B": 200.0, "C": 0.0}
    assert wbr.allocation({"A": {"eligible": True, "score": 0.1}, "B": {"eligible": False, "score": 9.9}}, rank="score") == {"A": 200.0, "B": 0.0}
    assert wbr.allocation({"A": {"eligible": False, "score": 0.1}, "B": {"eligible": False, "score": 9.9}}, rank="score") == {"A": 0.0, "B": 0.0}


def test_past_d2_feature_cutoff_under_future_perturbation():
    start, d = date(2026, 1, 1), date(2026, 4, 15)
    base = _bars(start, 120)
    perturbed = {k: (SimpleNamespace(opening=1.0, high=9e5, low=0.1, close=1e4, quote=1.0) if k >= d - DAY else v)
                 for k, v in base.items()}
    truncated = {k: v for k, v in base.items() if k <= d - 2 * DAY}
    model = {
        "prior": (0.01, 0.02),
        "basic": {"mu": [0.0] * 15, "sd": [1.0] * 15, "beta": [[0.01, 0.02]] + [[0.0, 0.0]] * 15},
        "risk": {"mu": [0.0] * 21, "sd": [1.0] * 21, "beta": [[0.01, 0.02]] + [[0.0, 0.0]] * 21},
    }
    assert wbr.inputs(base, d - 2 * DAY) == wbr.inputs(perturbed, d - 2 * DAY) == wbr.inputs(truncated, d - 2 * DAY)
    assert wbr.predict(base, d, model) == wbr.predict(perturbed, d, model) == wbr.predict(truncated, d, model)


def test_adverse_and_outcome_seven_day_low_excluding_exit_and_endpoint_open():
    d = date(2026, 2, 1)
    bars = {d + i * DAY: SimpleNamespace(opening=100.0, high=110.0, low=95.0, close=100.0, quote=6e6) for i in range(-10, 12)}
    bars[d - 7 * DAY].low = 1.0
    bars[d + DAY].low = 1.0
    bars[d - 6 * DAY].low = 80.0
    assert wbr.adverse(bars, d) == pytest.approx(0.20)
    assert wbr.adverse({d + i * DAY: SimpleNamespace(low=105.0, close=100.0) for i in range(-7, 1)}, d) == 0.0
    bars[d + 2 * DAY].opening, bars[d + 2 * DAY].close = 100.0, 999.0
    bars[d + 8 * DAY].low = 75.0
    bars[d + 9 * DAY].opening, bars[d + 9 * DAY].low = 125.0, 1.0
    ret, loss = wbr.outcome(bars, d)
    assert ret == pytest.approx(math.log(125.0 / 100.0)) and loss == pytest.approx(0.25)


def test_liquidity_and_trend_eligibility():
    start, cutoff = date(2026, 1, 1), date(2026, 4, 15)
    bars = _bars(start, 110)
    for i in range(7):
        bars[cutoff - i * DAY].quote = 2e6 if i < 3 else 5e6
    bars[cutoff - 7 * DAY].quote = 1e5
    assert wbr.inputs(bars, cutoff)[1] is True
    bars[cutoff].quote = 2e6 - 1.0
    assert wbr.inputs(bars, cutoff)[1] is False
    for i in range(7):
        bars[cutoff - i * DAY].quote = 5e6 - 1.0 if i < 4 else 6e6
    assert wbr.inputs(bars, cutoff)[1] is False
    assert wbr.inputs(_bars(start, 110, step=1.0, quote=1e7), cutoff)[1] is False


def test_heads_unclipped_negative_growth_doubled_bounded_downside():
    ret, loss = wbr.heads({"mu": [0.0], "sd": [1.0], "beta": [[-0.8, 0.2], [0.0, 0.0]]}, [0.0])
    assert ret == pytest.approx(-0.8) and loss == pytest.approx(0.4)
    assert wbr.heads({"mu": [0.0], "sd": [1.0], "beta": [[-0.4, -0.1], [0.0, 0.0]]}, [0.0]) == (-0.4, 0.0)
    assert wbr.heads({"mu": [0.0], "sd": [1.0], "beta": [[0.1, 0.6], [0.0, 0.0]]}, [0.0]) == (0.1, 1.0)
    with pytest.raises(ValueError):
        wbr.heads({"mu": [0.0], "sd": [1.0], "beta": [[float("nan"), 0.1], [0.0, 0.0]]}, [0.0])


def test_no_pretrained_artifacts_and_fit_guards():
    src = inspect.getsource(wbr)
    assert "artifacts" not in src and "open(" not in src and "Path" not in src
    start = date(2025, 1, 1)
    tape = {"A": _bars(start, 400, step=1.003), "B": _bars(start, 400, step=1.004)}
    spec = {"train": ["2025-01-01", "2025-12-31"], "validation": ["2026-01-07"], "groups": [["A", "B"]]}
    with pytest.raises(ValueError):
        wbr.fit(tape, {**spec, "validation": ["2026-01-06"]})
    with pytest.raises(ValueError):
        wbr.fit(tape, {**spec, "train": ["2025-01-01", "2025-06-01"]})
    fitted = wbr.fit(tape, spec)
    sig = {s: wbr.predict(tape[s], date(2026, 1, 15), fitted) for s in ("A", "B")}
    assert sum(wbr.allocation(sig, rank="score").values()) == 400.0
