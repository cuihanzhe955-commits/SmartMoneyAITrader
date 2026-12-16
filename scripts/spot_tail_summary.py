"""Human-readable, reproducible attribution for the separate historical research ledgers."""

from datetime import UTC, datetime

import numpy as np

from scripts import spot_analogy as memory
from scripts import spot_model_store as store
from scripts import spot_tail_comparison as audit
from scripts import spot_tail_data as d

check = store.require
OUTPUT = d.ROOT / "audit"
ARMS = {
    "old": "原模型",
    "raw15": "上轮未校准",
    "cal15": "上轮校准",
    "tail_affine": "本轮沿用线性校准",
    "tail_raw": "本轮未校准",
    "tail_no_guard": "本轮关掉新增风险限制",
    "tail_scratch": "本轮同结构从零训练",
    "tail": "本轮主模型",
}


def fixed_budget(t, old_flags, new_flags, truth):
    """Equalise turnover by averaging the two policies' unit-ticket P&L in overlapping months."""
    check(
        truth.shape == old_flags.shape == new_flags.shape == (len(t), 8)
        and old_flags.dtype == new_flags.dtype == bool,
        "comparison dimensions",
    )
    gross = 1 + truth / 10000
    pnl = 25 * (gross * 0.9985 * 0.999 / 1.0015 / 1.001 - 1)
    months = np.array(
        [datetime.fromtimestamp(int(s) / 1000, UTC).strftime("%Y-%m") for s in t]
    )
    a = b = common = 0
    scopes = {}
    for month in sorted(set(months)):
        subset = months == month
        left = pnl[subset][old_flags[subset]]
        right = pnl[subset][new_flags[subset]]
        k = min(len(left), len(right))
        scopes[month] = {"old": len(left), "new": len(right), "count": k}
        if k:
            a += float(left.mean()) * k
            b += float(right.mean()) * k
            common += k
    return {
        "months": scopes,
        "matched_tickets": common,
        "old": a if common else None,
        "new": b if common else None,
        "delta": (b - a) if common else None,
    }


def classify(v):
    """Identify why the candidate does or does not act. Include nonchosen alternatives separately."""
    tradable = v["eligible"].copy()
    net = v["tail_net"]
    severity = net - 12.5 * v["tail_loss"] - 0.05 * v["tail_excess"]
    state = np.full(len(net), "context", dtype="<U26")
    state[tradable] = "below_cost"
    state[tradable & (net > 0)] = "basic_risk"
    state[tradable & (net > 12.5 * v["tail_loss"])] = "severity"
    state[tradable & (severity > 0)] = "tail_veto"
    cleared = tradable & (severity > 0) & (v["tail_extreme"] < 0.25)
    state[cleared] = "other_rank"
    rows = v["tail_flag"]
    check(not (rows & ~cleared).any(), "unqualified ticket")
    score = np.where(cleared, severity, -np.inf).reshape(-1, 8)
    top = score.argmax(axis=1)
    flag = np.zeros_like(score, dtype=bool)
    flag[np.arange(len(top)), top] = np.isfinite(score.max(axis=1))
    check(np.array_equal(flag.ravel(), rows), "decision reconstruction mismatch")
    state[rows] = "selected"
    groups = {}
    for name in (
        "below_cost",
        "basic_risk",
        "severity",
        "tail_veto",
        "other_rank",
        "selected",
    ):
        mask = state == name
        groups[name] = {
            "n": int(mask.sum()),
            "severe": int((v["observed_adverse"][mask] >= 300 - 1e-9).sum()),
            "gross_mean_bp": float(v["truth"][mask].mean()) if mask.any() else None,
        }
    check(
        sum(r["n"] for r in groups.values()) == int(tradable.sum()), "lost opportunity"
    )
    return groups


def fmt(x):
    return "无" if x is None else f"{x:+.4f}"


def summary(r, verified, supplement, op):
    ref = verified["all"]
    q = r["combined"]
    main = ref["books"]["tail"]["base"]
    risk = q["risk"]
    case = r["known_incident"]
    a = supplement["test"]["all"]
    lines = [
        "# GPU 续训后 · 新样本独立对账",
        "",
        "**离线联合验收"
        + ("通过，仍需前向验证。" if r["passed"] else "未通过。")
        + "** 本次未替换工作台权重，不涉及真实资金。",
        "",
        (
            "每组独立从 400 USDT 开始，单次基础投入 25 USDT，持有 4 小时。单边手续费 0.10%、滑点 0.15%，压力档只将滑点加倍。"
            "收益均为模拟结果。空仓行列出实际现金变化和回撤，不能计作盈利。"
        ),
        "",
        "| 版本 | 二季度净额 | 三季度净额 | 半年净额 | 半年净收益率 | 最大回撤 | 成交 | 每笔净额 | 双倍滑点 | 去最佳周 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in [*ARMS.items(), ("memory", "历史相似度辅助，仅观察")]:

        def book(scope, level="base", arm=name):
            if arm == "memory":
                return supplement["test"][scope][level]["adjusted"]
            return verified[scope]["books"][arm][level]

        b = book("all")
        cells = [
            label,
            fmt(book("Q2")["net"]),
            fmt(book("Q3")["net"]),
            fmt(b["net"]),
            f"{b['return_pct']:+.3f}%",
            f"{b['drawdown_pct']:.3f}%",
            str(b["tickets"]),
            fmt(b["mean"]),
            fmt(book("all", "stress")["net"]),
            fmt(b["without_best_week"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 交易减少与质量",
        "",
        (
            f"主模型毛额 {fmt(main['gross'])}，手续费 {main['fee']:.4f}，滑点 {main['slip']:.4f}，"
            f"净额 {fmt(main['net'])}。{main['tickets']} 笔中 {main['wins']} 笔盈利，覆盖 {main['active_weeks']} 个活跃周。"
        ),
    ]
    if main["tickets"]:
        chosen = q["funnel"]["tail"]
        basket = q["total"]["tail"]["books"]["basket"]["base"]
        lines += [
            (
                f"主模型买入时平均预测毛收益 {chosen['chosen_mean_predicted_bp']:.2f} 个基点，实际 {chosen['chosen_mean_realized_bp']:.2f} 个基点。"
                f"同一时间等投入六币篮子净额 {fmt(basket['net'])}。"
            )
        ]
    match = op["matched_turnover"]
    if match["matched_tickets"]:
        lines += [
            (
                f"只在双方都开仓的月份，按当月笔数较少的一方折算，合计 {match['matched_tickets']} 笔。原模型为 {fmt(match['old'])}，主模型为 {fmt(match['new'])}。"
                "这是按月等换手的均值比较，交易时点和币种仍有差异。"
            )
        ]
    else:
        lines += ["两组没有共同活跃月，不能据空仓认定模型质量改善。"]
    for key, label in [("tail_no_guard", "新增风险限制"), ("tail_raw", "本轮分组校准")]:
        change = ref["impact"]["base"][key + "_to_tail"]
        blocked = change["removed"]
        lines += [
            "",
            (
                f"{label}移除了 {blocked['n']} 笔。被移除交易中盈利合计 {fmt(blocked['gains'])}、亏损合计 {fmt(blocked['losses'])}，"
                f"新增 {change['added']['n']} 笔净额 {fmt(change['added']['net'])}。合计净额变化 {fmt(change['delta'])}。"
            ),
        ]
    f = q["funnel"]["tail"]
    lines += [
        "",
        "## 入场筛选与极端风险",
        "",
        (
            f"{f['universe']} 个标的时点中，{f['positive_after_cost']} 个预计收益覆盖成本，{f['after_dip_allowance']} 个通过基础风险扣分，"
            f"{f['after_severity']} 个通过下跌幅度扣分，{f['after_tail_veto']} 个通过深跌否决，最后择一成交 {f['entries']} 笔。"
        ),
        (
            f"途中最大下跌幅度预测绝对误差 {risk['adverse_mae']:.2f} 个基点，固定历史中位数为 {risk['baseline_adverse_mae']:.2f}。"
            f"当期末下跌时，幅度误差 {risk['downside_mae']:.2f} 个基点，常数对照 {risk['baseline_downside_mae']:.2f}。"
        ),
        (
            f"期间内跌幅至少 3% 的 {risk['events']} 个样本，识别 {risk['caught']} 个，漏报 {risk['missed']} 个，误报 {risk['false_alerts']} 个。"
            f"深跌概率的 Brier 误差为 {risk['tail_brier']:.6f}，校准期固定频率为 {risk['baseline_tail_brier']:.6f}，越小越好。"
        ),
        "",
        "## UNI 已见反例",
        "",
        (
            f"2026 年 2 月 12 日 00:00 北京时间。上轮未校准版买入并净亏 2.2832 USDT，原版及上轮校准版未买。新主模型预计上涨 {case['tail']['pred'] / 100:.3f}%，"
            f"深跌评分 {case['tail']['extreme']:.2%}，门槛 25%。去掉新增风险限制后{'会买' if case['tail_no_guard']['flag'] else '未买'}，"
            f"主模型{'会买' if case['tail']['flag'] else '未买'}。该例没有计入新样本收益。"
        ),
        "",
        "## 额外检验 · 在历史中找相似行情",
        "",
        (
            f"只取 2024 年 4 月底及以前的 {supplement['library']['n']:,} 条记录。每个标的时点匹配 64 个不同 UTC 日期，每天最多投一票。"
            "只允许取消主模型选择，不允许增加交易。额外实验在测试行情下载前独立登记。"
        ),
        (
            f"融合后的深跌概率 Brier 误差 {a['mixed']['brier']:.6f}。按入场周整组重抽样，"
            f"差值的 95% 描述性区间 [{a['paired_brier']['interval95'][0]:+.6f}, {a['paired_brier']['interval95'][1]:+.6f}]。"
            f"共有 {a['unfamiliar']} 个时点超出历史参考范围。额外拦下 {supplement['changed']} 笔，净额变化 {fmt(a['base']['effect']['delta'])}。"
            "不据此更换主模型。"
        ),
        "",
        "## 样本边界和证据",
        "",
        (
            "本次新评分为 2026 年 4 至 9 月的 BCH、BNB、DOT、LTC、TRX、UNI 联合分钟样本。BTC、ETH 仅作背景，日期在其他资产研究中有重叠。"
            "按分钟收盘价对账，不覆盖分钟内极值和真实盘口排队。独立实现逐分钟重算 12 组基线和候选的交易成本、连续权益及最大回撤。"
        ),
        (
            f"评分文件 SHA-256 为 `{verified['evidence']}`。详见同目录的 `independent.json`、`attribution.json`，"
            "以及上级目录下的 `holdout/result.json`、`analogy/outcome.json` 和 `verified.json`。"
        ),
    ]
    return ("\n".join(lines) + "\n").encode("utf8")


def run():
    r = d.read(audit.ROOT / "result.json")
    verified = d.read(OUTPUT / "independent.json")
    extra = d.read(memory.ROOT / "outcome.json")
    known = d.read(memory.ROOT / "known-incident.json")
    check(
        known["tail"] == r["known_incident"]
        and known["analogy"] == extra["known_case"],
        "incident mismatch",
    )
    check(
        extra["parent"]
        == verified["evidence"]
        == store.digest(audit.ROOT / "result.json")
        and extra["files"] == store.digest(memory.ROOT / "decisions.npz")
        and verified["reconciled"]
        and r["forecasts"] == store.digest(audit.ROOT / "forecasts.npz"),
        "evidence mismatch",
    )
    with np.load(audit.ROOT / "forecasts.npz", allow_pickle=False) as f:
        v = dict(f)
    t = v["timestamp"][::8]
    units = fixed_budget(
        t,
        v["old_flag"].reshape(-1, 8),
        v["tail_flag"].reshape(-1, 8),
        v["truth"].reshape(-1, 8),
    )
    op = {
        "matched_turnover": units,
        "selection": classify(v),
        "weights": d.model_id(),
        "code": store.digest(__file__),
    }
    store.publish_file(OUTPUT / "attribution.json", data=store.encode(op))
    store.publish_file(OUTPUT / "COMPARISON.md", data=summary(r, verified, extra, op))
    print("Report", OUTPUT / "COMPARISON.md")


if __name__ == "__main__":
    run()
