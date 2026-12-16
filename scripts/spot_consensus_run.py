"""One offline low-priority CUDA fit and one chronologically sealed replay. No order interface."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from scripts import spot_consensus_data as data
from scripts import spot_consensus_eval as ev
from scripts import spot_consensus_train as train
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds
from scripts.spot_filter_run import offline

ROOT = data.ROOT
RECEIPT = "3b8691a80076718b5376d7a81760059a3d824b35fc12959857cfaf0b5d4a0f5c"
check = ds.check
ARMS = {
    "old": "原机会模型",
    "agree": "原双模型共识",
    "updated": "仅更新第二模型",
    "consensus": "新共识与成本门槛",
}


def protected():
    before = d.d.load_json(ROOT / "before.json")
    for group in ("files", "prior_files"):
        for file, digest in before[group].items():
            check(ds.digest(Path(file)) == digest, "frozen dependency changed")
    for job, digest in before["ongoing"].items():
        check(ds.digest(d.d.ROOT / job / "run.json") == digest, "observer config changed")
    check(
        ds.digest(data.PREVIOUS / "holdout/result.json") == before["comparison"]
        and ds.digest(data.PREVIOUS / "models/model.json") == before["old_model"],
        "previous research changed",
    )
    return {path.as_posix(): ds.digest(path) for path in sorted(Path("scripts").glob("spot_consensus*.py"))}


def event(stage, **fields):
    item = {"stage": stage, "at": ds.ms(), **fields}
    with (ROOT / "events.jsonl").open("ab") as file:
        file.write(ds.encode(item) + b"\n")
        file.flush()
        os.fsync(file.fileno())
    print(item, flush=True)


def n(value, unit="", precision=3):
    return "—" if value is None else f"{value:.{precision}f}{unit}"


def table(r, level):
    lines = [
        "| 方案 | 笔数 / 时点 | 毛损益 | 成本 | 成本占毛利润 | 单笔净额 | 净额 | 收益率 | 最大回撤 | 去最佳周净额 | 去最佳周回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in ARMS.items():
        book = ev.ledger(r, key, level)
        m = r[key]["costs"][level]
        rem = m["without_best_week"] or {}
        fields = [
            title,
            f"{book['tickets']} / {book['groups']}",
            n(book["gross"]),
            n(book["slip"] + book["fee"]),
            n(m["cost_share_pct"], "%", 2),
            n(m["net_per_ticket"], "", 4),
            n(book["net"]),
            n(book["return_pct"], "%"),
            n(book["drawdown_pct"], "%"),
            n(rem.get("net")),
            n(rem.get("drawdown_pct"), "%"),
        ]
        lines.append("| " + " | ".join(fields) + " |")
    return lines


def summary(result, q, model):
    lines = [
        "# 双模型共识与交易成本验证",
        "",
        (
            f"模型使用 {model['device']} 训练。训练期从 {model['training'][0]} 到 {model['training'][-1]}，共 {model['n']:,} 行。"
            f"验证月份为 {'、'.join(result['monthly'])}。金额单位为 USDT。"
        ),
        "",
        "历史研究门槛"
        + ("通过。仍需独立前向验证。" if result["gate"]["passed"] else "未通过。保留原模型和现有模拟。"),
        "",
        "## 合并结果",
        "",
        *table(result["total"], "base"),
        "",
        "### 双倍滑点",
        "",
        *table(result["total"], "stress"),
        "",
        (
            "每组初始资金 400，每笔 25。手续费每边 0.10%，滑点每边 0.15%，压力情景每边 0.30%。"
            "费用和滑点均已扣除。每分钟重估即时清算净值，最大回撤按净值相对此前峰值计算。"
        ),
        "",
        (
            "成本占比为手续费加滑点除以扣成本前毛利润。毛利润不为正时该比例没有可解释的分母。"
            "空仓、没有可比数据或不足两个活跃周的相关指标显示为横线。"
        ),
    ]
    for level, name in (("base", "常规"), ("stress", "压力")):
        data_rows = result["total"]
        lines.extend(["", f"### {name}成本下的最佳周与对照", ""])
        for key in ("agree", "consensus"):
            book = ev.ledger(data_rows, key, level)
            stats = data_rows[key]["costs"][level]
            rem = stats["without_best_week"] or {}
            lines.append(
                f"- {ARMS[key]}的手续费为 {n(book['fee'])}，滑点为 {n(book['slip'])}。"
                f"最佳入场周为 {stats['removed_week'] or '无'}，剔除后其余 {rem.get('tickets', '—')} 笔净额为 {n(rem.get('net'))}。"
            )
        a = ev.ledger(data_rows, "consensus", level)
        b = ev.ledger(data_rows, "agree", level)
        if a["tickets"] and b["tickets"]:
            ratio = a["tickets"] / b["tickets"]
            lines.append(
                f"- 新共识相对原共识净额变化为 {n(a['net'] - b['net'])}。"
                f"将原共识的投入按持仓小时等比例折算到新共识后，差额为 {n(a['net'] - b['net'] * ratio)}，仅作事后归因。"
            )
    primary = result["total"]["consensus"]
    m = primary["costs"]["base"]
    lines.extend(
        [
            "",
            "## 单笔预测与实际",
            "",
            (
                f"新共识预测的平均单笔净额为 {n(primary['expected_net_per_ticket'], '', 4)}，"
                f"减去两模型各自的种子间标准差后为 {n(primary.get('conservative_net_per_ticket'), '', 4)}，"
                f"实际历史回放为 {n(m['net_per_ticket'], '', 4)}。预测门槛不保证实际成交获利。"
            ),
        ]
    )
    for month, r in result["monthly"].items():
        lines.extend(["", f"## {month}", "", *table(r, "base")])
    lines.extend(["", "## 数据覆盖与限制", ""])
    if result["omitted"]:
        for month, defects in result["omitted"].items():
            note = "、".join(
                f"{g['asset']} 缺 {g['missing']} 分钟，重复 {g['duplicate']} 分钟" for g in defects
            )
            lines.append(f"- {month} 整月排除。{note}。")
        lines.append("- 本轮缺少预定月份。其余结果只作研究，不能通过完整验收。")
    lines.extend(
        [
            f"- 采用币安官方历史现货月档，逐份核对 SHA-256 与分钟轴。共使用 {sum(q['minutes'][m] for m in q['holdout']):,} 个验证分钟，每分钟八币。未补价或挑选盈利月份。",
            "- 之前未在本地同类八币分钟面板记录中找到这些验证月份。其他周期的研究可能有日期重叠。这是历史复验，不能替代前向模拟。",
            "- 两套对照同样只用验证期之前的数据重新训练，未将后来训练的权重用于以前的年份。单独更新第二模型的结果用于分辨模型和门槛的影响。",
            "- 每四小时一次决策，延迟一分钟按收盘价模拟入场，持有四小时。各月独立预热，不跨月持仓。没有使用盘口成交或真实账户。",
            "- 判断须同时满足原模型同意、第二模型扣除分歧后覆盖成本、两模型保守平均毛收益覆盖两倍基础成本且压力后净收益为正。未设必须开仓的配额。",
            "- 每种方案、每档成本根据 UTC 入场周单独找出贡献最高的一周，删除该周所有入场后重新核对逐分钟净值及账本。未把多个币种同一时刻入场当成多次独立机会。",
            "- 可在 holdout/result.json 查看每月及压力明细、等投入篮子、随机篮子、成本占盈利交易毛额的比例和验收项。全量预测与现金流见同目录 predictions.npz、cashflows.jsonl。",
            "",
            "研究验收未通过项为 " + "、".join(result["gate"]["reasons"])
            if result["gate"]["reasons"]
            else "研究门槛全部通过。",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    sys.addaudithook(offline)
    start = time.perf_counter()
    p = data.plan()
    frozen = protected()
    q = data.receipt(p, RECEIPT)
    check(
        not any(
            (ROOT / name).exists()
            for name in ("holdout", "run.json", "finished.json", "events.jsonl", "comparison.md")
        )
        and not any((ROOT / "models").iterdir()),
        "experiment already exists",
    )
    ds.save(
        ROOT / "run.json",
        {
            "pid": os.getpid(),
            "started": ds.ms(),
            "protocol": data.LOCK,
            "receipt": RECEIPT,
            "source": frozen,
            "promotion": False,
            "offline": True,
        },
    )
    try:
        torch, room = tr.prepare_cuda()
        event("cuda_ready", device=torch.cuda.get_device_name(0), torch=str(torch.__version__), members=27)
        model = train.fit(p, torch, room, RECEIPT, event)
        event("frozen_before_scoring", model=model)
        check(protected() == frozen, "dependencies changed during fit")
        result = ev.evaluate(p, model, RECEIPT, event)
        out = ROOT / "holdout"
        check(
            protected() == frozen
            and ds.digest(ROOT / "models/model.json") == model
            and ds.digest(out / "result.json") == result,
            "changed during scoring",
        )
        r = d.d.load_json(out / "result.json")
        check(
            ds.digest(out / "predictions.npz") == r["signals"]
            and ds.digest(out / "cashflows.jsonl") == r["ledger"],
            "ledger or predictions changed",
        )
        report = summary(r, q, d.d.load_json(ROOT / "models/model.json"))
        with (ROOT / "comparison.md").open("xb") as f:
            f.write(report.encode("utf8"))
        record = {
            "at_ms": ds.ms(),
            "seconds": time.perf_counter() - start,
            "model": model,
            "result": result,
            "summary": ds.digest(ROOT / "comparison.md"),
            "research_gate": r["gate"]["passed"],
            "protected_inputs_unchanged": True,
            "promotion": False,
            "offline": True,
            "exit": 0,
        }
        ds.save(ROOT / "finished.json", record)
        event("complete", **record)
    except BaseException as exc:
        event("failed", kind=type(exc).__name__, seconds=time.perf_counter() - start)
        raise


if __name__ == "__main__":
    main()
