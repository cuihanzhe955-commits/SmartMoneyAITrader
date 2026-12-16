"""scripts.weekly_retrain_stats 的合成数据单元测试。"""
import random

import pytest

from scripts.weekly_retrain_stats import interval, paired


def test_paired_small_fixed_example():
    """验证 n=4 固定样例的配对计数、均值、区间及首次并列去极值索引。"""
    current = [12.0, 5.0, 12.0, -2.0]
    reference = [10.0, 5.0, 13.0, -4.0]
    res = paired(current, reference)
    assert set(res) == {
        "n",
        "wins",
        "ties",
        "losses",
        "sum",
        "mean",
        "ci",
        "without_best",
        "without_best_excess",
        "best_index",
        "excess_index",
    }
    assert res["n"] == 4
    assert res["wins"] == 2
    assert res["ties"] == 1
    assert res["losses"] == 1
    assert res["sum"] == pytest.approx(3.0)
    assert res["mean"] == pytest.approx(0.75)
    assert res["ci"] == [pytest.approx(0.75), pytest.approx(0.75)]
    assert res["best_index"] == 0
    assert res["without_best"] == pytest.approx(15.0)
    assert res["excess_index"] == 0
    assert res["without_best_excess"] == pytest.approx(1.0)


def test_constant_series():
    """验证常数输入序列在有差值与相等两种情况下的统计结果。"""
    res = paired([3.5] * 6, [1.5] * 6)
    assert res["n"] == 6
    assert (res["wins"], res["ties"], res["losses"]) == (6, 0, 0)
    assert res["sum"] == pytest.approx(12.0)
    assert res["mean"] == pytest.approx(2.0)
    assert res["ci"] == [2.0, 2.0]
    assert res["best_index"] == 0
    assert res["without_best"] == pytest.approx(17.5)
    assert res["excess_index"] == 0
    assert res["without_best_excess"] == pytest.approx(10.0)

    equal_res = paired([3.5] * 6, [3.5] * 6)
    assert (equal_res["wins"], equal_res["ties"], equal_res["losses"]) == (0, 6, 0)
    assert equal_res["sum"] == 0.0
    assert equal_res["mean"] == 0.0
    assert equal_res["ci"] == [0.0, 0.0]
    assert equal_res["best_index"] == 0
    assert equal_res["without_best"] == pytest.approx(17.5)
    assert equal_res["excess_index"] is None
    assert equal_res["without_best_excess"] == 0.0


def test_zeros_and_neutral_weeks_preserved():
    """验证全零序列及含中性零差值周时不会丢弃零周。"""
    zeros = paired([0.0] * 5, [0.0] * 5)
    assert zeros["n"] == 5
    assert (zeros["wins"], zeros["ties"], zeros["losses"]) == (0, 5, 0)
    assert zeros["sum"] == 0.0
    assert zeros["mean"] == 0.0
    assert zeros["ci"] == [0.0, 0.0]
    assert zeros["best_index"] == 0
    assert zeros["without_best"] == 0.0
    assert zeros["excess_index"] is None
    assert zeros["without_best_excess"] == 0.0

    mixed = paired([0.0, 4.0, 0.0, -2.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    assert mixed["n"] == 6
    assert (mixed["wins"], mixed["ties"], mixed["losses"]) == (1, 4, 1)
    assert mixed["sum"] == pytest.approx(1.0)
    assert mixed["mean"] == pytest.approx(1.0 / 6.0)
    assert mixed["best_index"] == 1
    assert mixed["without_best"] == pytest.approx(-1.0)
    assert mixed["excess_index"] == 1
    assert mixed["without_best_excess"] == pytest.approx(-2.0)


def test_monotonic_inputs():
    """验证单调递增与单调递减（全负差值）输入及无正超额时保留总和。"""
    inc = paired([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0] * 6)
    assert inc["n"] == 6
    assert (inc["wins"], inc["ties"], inc["losses"]) == (6, 0, 0)
    assert inc["sum"] == pytest.approx(21.0)
    assert inc["mean"] == pytest.approx(3.5)
    assert inc["best_index"] == 5
    assert inc["without_best"] == pytest.approx(15.0)
    assert inc["excess_index"] == 5
    assert inc["without_best_excess"] == pytest.approx(15.0)
    assert 2.0 <= inc["ci"][0] <= inc["ci"][1] <= 4.5

    dec = paired([4.0, 3.0, 2.0, 1.0, 0.0], [5.0] * 5)
    assert dec["n"] == 5
    assert (dec["wins"], dec["ties"], dec["losses"]) == (0, 0, 5)
    assert dec["sum"] == pytest.approx(-15.0)
    assert dec["mean"] == pytest.approx(-3.0)
    assert dec["best_index"] == 0
    assert dec["without_best"] == pytest.approx(6.0)
    assert dec["excess_index"] is None
    assert dec["without_best_excess"] == pytest.approx(-15.0)


def test_tie_threshold_boundaries():
    """验证 1e-7 平局阈值边界：abs<=1e-7 判平，>1e-7 判胜，<-1e-7 判负。"""
    current = [1e-7, -1e-7, 1.1e-7, -1.1e-7, 0.0]
    reference = [0.0, 0.0, 0.0, 0.0, 0.0]
    res = paired(current, reference)
    assert res["n"] == 5
    assert res["wins"] == 1
    assert res["ties"] == 3
    assert res["losses"] == 1
    assert res["best_index"] == 2
    assert res["excess_index"] == 2


def test_interval_block_protocol_invariants():
    """验证固定 4 周非循环分块、0..n-4 起点及末块截断协议。"""
    # n=5 时起点仅能取 0 或 1，末块截断为 1 周（只能取索引 0 或 1 的 0.0），故每次抽样均值恒为 2.0
    assert interval([0.0, 0.0, 0.0, 10.0, 0.0]) == [2.0, 2.0]

    # n=5 时首块总和仅能为 0.0 或 100.0，末位截断只能取 0.0，故均值为 0.0 或 20.0
    lo, hi = interval([0.0, 0.0, 0.0, 0.0, 100.0])
    assert lo in (0.0, 20.0)
    assert hi in (0.0, 20.0)
    assert 0.0 <= lo <= hi <= 20.0


@pytest.mark.parametrize(
    "bad_values",
    [
        [],
        [1.0],
        [1.0, 2.0, 3.0],
        [True, 1.0, 2.0, 3.0],
        [1.0, False, 2.0, 3.0],
        [float("nan"), 1.0, 2.0, 3.0],
        [1.0, float("inf"), 2.0, 3.0],
        [1.0, float("-inf"), 2.0, 3.0],
        ["1.0", 2.0, 3.0, 4.0],
        [None, 1.0, 2.0, 3.0],
        "1234",
        {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0},
    ],
)
def test_interval_rejects_invalid_inputs(bad_values):
    """验证 interval 拒绝长度不足 4、bool、非有限数及非数值序列。"""
    with pytest.raises(ValueError):
        interval(bad_values)


@pytest.mark.parametrize(
    "cur,ref",
    [
        ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0]),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        ([True, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0, 0.0], [0.0, False, 0.0, 0.0]),
        ([float("nan"), 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0, 0.0], [0.0, float("inf"), 0.0, 0.0]),
    ],
)
def test_paired_rejects_invalid_inputs(cur, ref):
    """验证 paired 拒绝不等长、不足 4 周、bool 及非有限数值。"""
    with pytest.raises(ValueError):
        paired(cur, ref)


def test_reproducibility_and_no_global_rng_side_effects():
    """验证调用 interval/paired 完全可复现且不污染全局 random 状态。"""
    cur = [3, 1, 4, 1, 5, 9, 2]
    ref = [2, 2, 1, 1, 3, 4, 5]
    diffs = [c - r for c, r in zip(cur, ref)]
    cur_copy = list(cur)
    ref_copy = list(ref)

    random.seed(999)
    expected_next = random.random()

    random.seed(999)
    ci_first = interval(diffs)
    res_first = paired(cur, ref)
    assert random.random() == expected_next

    random.seed(123)
    _ = random.random()
    ci_second = interval(diffs)
    res_second = paired(cur, ref)

    assert ci_first == ci_second
    assert res_first == res_second
    assert cur == cur_copy
    assert ref == ref_copy
