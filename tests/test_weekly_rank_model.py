"""scripts.weekly_rank_model 离线单元测试。"""
from datetime import date
from math import exp, nan
from types import SimpleNamespace

import pytest

from scripts.research_weekly_spot import DAY
from scripts.weekly_rank_model import N, centered, choose, decision, estimate, infer


def _panel(n_dates=52, t0=1.0, t1=0.25, shift_x=0.0, shift_y=0.0):
    """构造带日期与成对截面样本的合成训练面板。"""
    start = date(2025, 10, 1)
    rows = []
    for i in range(n_dates):
        d = start + i * DAY
        dx, dy = shift_x * (i + 1), shift_y * (i + 1)
        x_hi = [1.0 + dx] + [dx] * (N - 1)
        x_lo = [-1.0 + dx] + [dx] * (N - 1)
        rows.append((d, [("A", x_hi, (t0 + dy, t1 + dy)), ("B", x_lo, (-t0 + dy, -t1 + dy))]))
    return rows


def _bars(cutoff, rate, quote=6e6):
    """构造截至 cutoff 的合成日线序列（不含未来 bar）。"""
    bars = {}
    for i in range(86):
        c = 100.0 * exp(rate * (85 - i))
        bars[cutoff - i * DAY] = SimpleNamespace(
            opening=c, high=c * 1.01, low=c * 0.99, close=c, quote=quote, trades=1000
        )
    return bars


def test_choose_threshold_ties_and_validation():
    """验证严格 0.005 阈值、平局与 None、缺分及 NaN 校验。"""
    hist = {"A": [0.0] * 28, "B": [0.0] * 28, "C": [0.0] * 28}
    half = {"A": 200.0, "B": 200.0, "C": 200.0}
    assert choose(hist, hist, {"A": (0.005, 0.0), "B": (0.0, 0.0), "C": (0.0, 0.0)}) == (half, None)
    best_min, shift_min = choose(hist, hist, {"A": (0.006, 0.0), "B": (0.0, 0.0), "C": (0.0, 0.0)})
    assert best_min == {"A": 300.0, "B": 100.0, "C": 200.0} and shift_min["add"] == "A"
    assert choose(hist, hist, {"A": (0.01, 0.0), "B": (0.01, 0.0), "C": (0.01, 0.0)}) == (half, None)
    best_tie, shift_tie = choose(hist, hist, {"A": (0.02, 0.0), "B": (0.02, 0.0), "C": (0.0, 0.0)})
    assert best_tie == {"A": 300.0, "B": 200.0, "C": 100.0}
    assert (shift_tie["add"], shift_tie["reduce"]) == ("A", "C")
    with pytest.raises(ValueError):
        choose(hist, hist, {"A": (0.02, 0.0), "B": (0.0, 0.0)})
    with pytest.raises(ValueError):
        choose(hist, hist, {"A": (nan, 0.0), "B": (0.0, 0.0), "C": (0.0, 0.0)})


def test_choose_adverse_and_variance_vetoes():
    """验证不利波动否决与高波动币种方差否决（对比 raw 放行）。"""
    flat = {"A": [0.0] * 28, "B": [0.0] * 28}
    adv_sig = {"A": (0.05, 0.02), "B": (0.01, 0.01)}
    assert choose(flat, flat, adv_sig, risk=True) == ({"A": 200.0, "B": 200.0}, None)
    raw_adv, adv_shift = choose(flat, flat, adv_sig, risk=False)
    assert raw_adv == {"A": 300.0, "B": 100.0} and adv_shift["add"] == "A"

    vol_hist = {"A": [0.04 if i % 2 == 0 else -0.04 for i in range(28)], "B": [0.0] * 28}
    vol_sig = {"A": (0.03, 0.0), "B": (0.01, 0.0)}
    assert choose(vol_hist, vol_hist, vol_sig, risk=True) == ({"A": 200.0, "B": 200.0}, None)
    raw_vol, vol_shift = choose(vol_hist, vol_hist, vol_sig, risk=False)
    assert raw_vol == {"A": 300.0, "B": 100.0}
    assert vol_shift["new_var"] > vol_shift["original_var"]


def test_regression_analytical_invariance_shuffle_and_embargo():
    """验证去中心化平移不变性、52+ 日解析斜率、确定性置乱与禁闭期后样本忽略。"""
    assert centered([[1.0, 2.0], [3.0, 4.0]]) == [[-1.0, -1.0], [1.0, 1.0]]
    base = _panel()
    m = estimate(base, 2026)
    assert m["n_dates"] == 52 and m["n_rows"] == 104
    assert m["scale"] == pytest.approx([1.0] * N, abs=1e-12)
    assert m["beta"][0] == pytest.approx([0.8, 0.2], abs=1e-12)
    for row in m["beta"][1:]:
        assert row == pytest.approx([0.0, 0.0], abs=1e-12)
    x_pair = [[1.0] + [0.0] * (N - 1), [-1.0] + [0.0] * (N - 1)]
    for row,expected in zip(infer(x_pair,m),[[0.8,0.2],[-0.8,-0.2]],strict=True):
        assert row == pytest.approx(expected, abs=1e-12)

    shifted_x = [[v + 3.5 for v in row] for row in x_pair]
    for row,expected in zip(infer(shifted_x,m),infer(x_pair,m),strict=True):
        assert row == pytest.approx(expected, abs=1e-12)
    m_shift = estimate(_panel(shift_x=2.5, shift_y=-4.0), 2026)
    assert m_shift["scale"] == pytest.approx(m["scale"], abs=1e-12)
    for row,expected in zip(m_shift["beta"],m["beta"],strict=True):
        assert row == pytest.approx(expected, abs=1e-12)

    s1 = estimate(base, 2026, shuffle=True)
    s2 = estimate(base, 2026, shuffle=True)
    assert s1["shuffle"] is True and s1["beta"] == s2["beta"] and s1["beta"] != m["beta"]

    after = [
        (date(2025, 12, 16), [("A", [1.0] + [0.0] * (N - 1), (99.0, 99.0)), ("B", [-1.0] + [0.0] * (N - 1), (-99.0, -99.0))]),
        (date(2026, 1, 5), [("A", [1.0] + [0.0] * (N - 1), (50.0, 50.0)), ("B", [-1.0] + [0.0] * (N - 1), (-50.0, -50.0))]),
    ]
    m_emb = estimate(base + after, 2026)
    assert (m_emb["n_dates"], m_emb["last_label"], m_emb["beta"]) == (m["n_dates"], m["last_label"], m["beta"])


def test_decision_raw_equal_capital_and_no_future_leakage():
    """验证 raw 未过滤分支、等额基准资金及未来 bar 不影响决策。"""
    d = date(2026, 1, 20)
    cutoff = d - 2 * DAY
    models = {"ai": estimate(_panel(), 2026), "shuffled": estimate(_panel(), 2026, shuffle=True)}
    tape = {"A": _bars(cutoff, 0.002), "B": _bars(cutoff, 0.0005), "C": _bars(cutoff, 0.001, quote=1e5)}
    out = decision(tape, d, models)
    assert out["targets"]["half"] == {"A": 200.0, "B": 200.0, "C": 0.0}
    assert out["targets"]["ai"] == {"A": 200.0, "B": 200.0, "C": 0.0} and out["shifts"]["ai"] is None
    assert out["targets"]["raw"] == {"A": 300.0, "B": 100.0, "C": 0.0}
    assert (out["shifts"]["raw"]["add"], out["shifts"]["raw"]["reduce"]) == ("A", "B")
    assert sum(out["targets"]["raw"].values()) == sum(out["targets"]["half"].values()) == 400.0

    future_tape = {s: dict(bars) for s, bars in tape.items()}
    for k in range(-1, 9):
        for s in future_tape:
            future_tape[s][d + k * DAY] = SimpleNamespace(
                opening=999.0, high=1200.0, low=1.0, close=999.0, quote=1e9, trades=99999
            )
    assert decision(future_tape, d, models) == out
