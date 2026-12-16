"""每周影子学习进度只读投影模块（纯内存映射，无 I/O，不参与训练、账本或晋升）。"""
from datetime import date, timedelta
import math

TIERS, ARMS = ("base", "stress", "severe"), ("ai", "previous", "half")
COMPACT_KEYS = {"version", "decision", "outcome_available", "reconciled", "cases"}
ARM_KEYS = {"net", "fee", "slippage", "dd", "capital"}
WEEK, TOL = timedelta(days=7), 1e-7

def _ensure(cond, msg):
    if not cond:
        raise ValueError(msg)

def _iso_date(value, label):
    _ensure(isinstance(value, str), f"{label} 必须为 ISO 日期字符串")
    d = date.fromisoformat(value)
    _ensure(d.isoformat() == value, f"{label} 须为 YYYY-MM-DD 格式: {value}")
    return d

def _num(value, label, *, non_neg=False):
    _ensure(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value), f"{label} 非有限数值")
    num = float(value)
    _ensure(not non_neg or num >= 0.0, f"{label} 不能为负数: {value}")
    return num

def _check_epoch(decision, avail):
    _ensure(_iso_date(avail, "outcome_available") == _iso_date(decision, "decision") + timedelta(days=9), "标签释放日须为 D+9")

def _require_keys(obj, keys, label):
    _ensure(isinstance(obj, dict) and set(obj) == keys, f"{label} 键集合或类型无效")
    return obj

def _check_caps(arms, tier):
    caps = [arms[arm]["capital"] for arm in ARMS]
    _ensure(max(caps) - min(caps) <= TOL, f"{tier} 三个方案的开仓金额不一致")

def _compact_arm(tier, arm, row, start):
    _ensure(isinstance(row, dict), f"{tier}.{arm} 记录无效")
    net, gross = _num(row.get("net"), f"{tier}.{arm}.net"), _num(row.get("gross"), f"{tier}.{arm}.gross")
    fee, slip = _num(row.get("fee"), f"{tier}.{arm}.fee", non_neg=True), _num(row.get("slippage"), f"{tier}.{arm}.slippage", non_neg=True)
    dd = _num(row.get("dd"), f"{tier}.{arm}.dd", non_neg=True)
    _ensure(abs((gross - fee - slip) - net) <= TOL, f"{tier}.{arm} 扣除手续费和滑点后净额不符")
    weeks = row.get("weeks")
    _ensure(isinstance(weeks, list) and len(weeks) == 1 and isinstance(weeks[0], dict), f"{tier}.{arm} 须恰好含 1 周记录")
    week = weeks[0]
    _ensure(week.get("start") == start, "周账本与决策日不匹配")
    for name, expected in (("initial", 10_000.), ("net", net), ("cost", fee + slip)):
        actual = _num(week.get(name), f"{tier}.{arm}.{name}")
        _ensure(abs(expected - actual) <= TOL, f"{tier}.{arm} 周账本的 {name} 与对照口径不符")
    cap = _num(week.get("capital"), f"{tier}.{arm}.capital", non_neg=True)
    return {"net": net, "fee": fee, "slippage": slip, "dd": dd, "capital": cap}

def compact(receipt):
    """校验并压缩单周 settled() 回执为 {version,decision,outcome_available,reconciled,cases}。"""
    _ensure(isinstance(receipt, dict) and receipt.get("development_only") is True, "仅接受 development_only=True")
    _ensure(receipt.get("released", False) is False, "不允许实盘发布或晋升标识")
    version = receipt.get("version")
    _ensure(isinstance(version, str) and bool(version), "version 必须为非空字符串")
    decision, avail, reconciled = receipt.get("decision"), receipt.get("outcome_available"), receipt.get("reconciled")
    _check_epoch(decision, avail)
    _ensure(type(reconciled) is bool, "reconciled 必须为严格布尔值")
    raw_cases = _require_keys(receipt.get("cases"), set(TIERS), "cases")
    valids = []
    for tier in TIERS:
        totals = _require_keys(raw_cases[tier].get("totals") if isinstance(raw_cases[tier], dict) else None, set(ARMS), f"{tier}.totals")
        for arm in ARMS:
            v = totals[arm].get("valid") if isinstance(totals[arm], dict) else None
            _ensure(type(v) is bool, f"{tier}.{arm}.valid 必须为严格布尔值")
            valids.append(v)
    _ensure(reconciled == all(valids), "三档成本的对账状态与明细不一致")
    if not reconciled:
        return {"version": version, "decision": decision, "outcome_available": avail, "reconciled": False, "cases": {}}
    cases = {}
    start = (date.fromisoformat(decision) + timedelta(days=1)).isoformat()
    for tier in TIERS:
        cases[tier] = {arm: _compact_arm(tier, arm, raw_cases[tier]["totals"][arm], start) for arm in ARMS}
        _check_caps(cases[tier], tier)
    return {"version": version, "decision": decision, "outcome_available": avail, "reconciled": True, "cases": cases}

def _validate_compact_row(row):
    _require_keys(row, COMPACT_KEYS, "compact_row")
    _check_epoch(row["decision"], row["outcome_available"])
    _ensure(type(row["reconciled"]) is bool, "reconciled 必须为严格布尔值")
    if not row["reconciled"]:
        _ensure(row["cases"] == {}, "无效周不允许包含 cases 或 PnL 数据")
        return
    cases = _require_keys(row["cases"], set(TIERS), "cases")
    for tier in TIERS:
        arms = _require_keys(cases[tier], set(ARMS), f"cases.{tier}")
        for arm in ARMS:
            entry = _require_keys(arms[arm], ARM_KEYS, f"cases.{tier}.{arm}")
            for field in ARM_KEYS:
                _num(entry[field], f"{tier}.{arm}.{field}", non_neg=(field != "net"))
        _check_caps(arms, tier)

def project(versions, compact_rows, tier):
    """将按时间排序的版本列表与紧凑回执前缀投影为最新在前的只读摘要。"""
    _ensure(tier in TIERS and isinstance(versions, (list, tuple)) and isinstance(compact_rows, (list, tuple)), "参数无效")
    _ensure(len(compact_rows) <= len(versions), "存在未配对或超出版本前缀的结算记录")
    seen_keys, prev_date, parsed = set(), None, []
    for item in versions:
        _ensure(isinstance(item, (list, tuple)) and len(item) == 2, "version 项必须为 (key, decision_iso)")
        key, decision_iso = item
        _ensure(isinstance(key, str) and bool(key) and key not in seen_keys, f"version 键无效或重复: {key}")
        d = _iso_date(decision_iso, "decision_iso")
        _ensure(prev_date is None or d - prev_date == WEEK, f"版本日期须严格每周递增且无缺口: {prev_date} -> {d}")
        seen_keys.add(key)
        prev_date = d
        parsed.append((key, decision_iso))
    settled_items, prev_diffs, half_diffs, invalid_count = [], [], [], 0
    for (key, decision_iso), row in zip(parsed, compact_rows):
        _validate_compact_row(row)
        _ensure(row["version"] == key and row["decision"] == decision_iso, "结算记录与版本前缀不匹配或错位")
        if row["reconciled"]:
            selected = {arm: dict(row["cases"][tier][arm]) for arm in ARMS}
            settled_items.append({"decision": decision_iso, "state": "ok", **selected})
            prev_diffs.append(selected["ai"]["net"] - selected["previous"]["net"])
            half_diffs.append(selected["ai"]["net"] - selected["half"]["net"])
        else:
            invalid_count += 1
            settled_items.append({"decision": decision_iso, "state": "invalid"})
    pending_items = [{"decision": d, "state": "pending"} for _, d in parsed[len(compact_rows):]]
    settled_count = len(compact_rows) - invalid_count
    clean = invalid_count == 0 and settled_count > 0
    return {"rows": list(reversed(settled_items + pending_items)), "issued": len(parsed), "pending": len(pending_items),
            "invalid": invalid_count, "settled": settled_count,
            "vs_previous": sum(prev_diffs) / settled_count if clean else None,
            "vs_half": sum(half_diffs) / settled_count if clean else None}
