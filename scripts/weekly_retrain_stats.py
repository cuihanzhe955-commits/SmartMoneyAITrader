"""离线开发阶段配对周度净收益描述性统计辅助模块（纯内存计算，无 I/O）。"""
import math
import random

_SEED = 125294
_BLOCK_SIZE = 4
_BOOTSTRAP_DRAWS = 4096
_TIE_TOL = 1e-7


def _validate_series(values, label):
    """校验输入为长度不少于 4 的有序有限实数序列（拒绝 bool），并转为 float 列表。"""
    if isinstance(values, (str, bytes, bytearray, dict, set, frozenset)):
        raise ValueError(f"{label} 必须为有序数值序列")
    try:
        raw = list(values)
    except TypeError as exc:
        raise ValueError(f"{label} 必须为可迭代数值序列") from exc
    if len(raw) < _BLOCK_SIZE:
        raise ValueError(f"{label} 长度不能少于 {_BLOCK_SIZE}")
    nums = []
    for idx, value in enumerate(raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label}[{idx}] 必须为有限实数且不能为 bool")
        nums.append(float(value))
    return nums


def _percentile(sorted_values, prob):
    """按线性插值索引 (N - 1) * p 计算已排序序列的分位数。"""
    pos = (len(sorted_values) - 1) * prob
    lo_idx = math.floor(pos)
    hi_idx = math.ceil(pos)
    if lo_idx == hi_idx:
        return sorted_values[lo_idx]
    frac = pos - lo_idx
    lo_val = sorted_values[lo_idx]
    hi_val = sorted_values[hi_idx]
    return lo_val + frac * (hi_val - lo_val)


def interval(values):
    """对配对周差均值执行固定分块自助法，返回双侧 [2.5%, 97.5%] 区间。"""
    nums = _validate_series(values, "values")
    n = len(nums)
    max_start = n - _BLOCK_SIZE
    rng = random.Random(_SEED)
    means = []
    for _ in range(_BOOTSTRAP_DRAWS):
        total = 0.0
        for offset in range(0, n, _BLOCK_SIZE):
            start = rng.randint(0, max_start)
            take = min(_BLOCK_SIZE, n - offset)
            for j in range(take):
                total += nums[start + j]
        means.append(total / n)
    means.sort()
    return [_percentile(means, 0.025), _percentile(means, 0.975)]


def paired(current, reference):
    """计算两组等长周度净收益序列的配对差值汇总与去极值敏感性指标。"""
    cur = _validate_series(current, "current")
    ref = _validate_series(reference, "reference")
    if len(cur) != len(ref):
        raise ValueError("current 与 reference 长度必须一致")
    n = len(cur)
    diffs = [c - r for c, r in zip(cur, ref)]
    wins = sum(1 for d in diffs if d > _TIE_TOL)
    losses = sum(1 for d in diffs if d < -_TIE_TOL)
    ties = n - wins - losses
    total_diff = sum(diffs)
    best_index = max(range(n), key=cur.__getitem__)
    without_best = sum(v for i, v in enumerate(cur) if i != best_index)
    pos_indices = [i for i, d in enumerate(diffs) if d > 0.0]
    if pos_indices:
        excess_index = max(pos_indices, key=diffs.__getitem__)
        without_best_excess = sum(d for i, d in enumerate(diffs) if i != excess_index)
    else:
        excess_index = None
        without_best_excess = total_diff
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "sum": total_diff,
        "mean": total_diff / n,
        "ci": interval(diffs),
        "without_best": without_best,
        "without_best_excess": without_best_excess,
        "best_index": best_index,
        "excess_index": excess_index,
    }
