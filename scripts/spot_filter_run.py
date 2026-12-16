"""Single-use CUDA study. Offline training and scoring only; no trading or scheduler hooks."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from scripts import spot_filter_data as data
from scripts import spot_filter_eval as ev
from scripts import spot_filter_train as train
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds

ROOT = data.ROOT
RECEIPT = "0968d1ebba82fa07edb7b71116fe66af7b069b43eb43b5dedba0a10944b401be"
check = ds.check


def offline(event, args):
    if event in ("socket.connect", "socket.connect_ex", "socket.sendto", "socket.getaddrinfo"):
        raise RuntimeError("offline-only filter study")


def protected():
    before = d.d.load_json(ROOT / "before.json")
    for group in ("files", "prior_files"):
        for filename, digest in before[group].items():
            check(ds.digest(Path(filename)) == digest, "previous inputs changed")
    for name, digest in before["ongoing"].items():
        check(ds.digest(d.d.ROOT / name / "run.json") == digest, "observer changed")
    check(
        ds.digest(ROOT / "candidates.json") == RECEIPT
        and ds.digest(ROOT / "inventory.json") == train.MANIFEST,
        "unsealed inputs",
    )
    return data.source_hashes()


def event(stage, **fields):
    item = {"at": ds.ms(), "stage": stage, **fields}
    with (ROOT / "events.jsonl").open("ab") as out:
        out.write(ds.encode(item) + b"\n")
        out.flush()
        os.fsync(out.fileno())
    print(stage, fields, flush=True)


def number(n, s=""):
    return "无成交或不足" if n is None else f"{n:+.3f}{s}"


def table(report, names):
    lines = [
        "| 对照 | 笔数 | 净额 USDT | 区间收益 | 最大回撤 | 滑点翻倍净额 | 剔除最佳周净额 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in names.items():
        a = ev.book(report, key, "base")
        b = ev.book(report, key, "stress")
        dd = "—" if a["drawdown_pct"] is None else f"{a['drawdown_pct']:.3f}%"
        lines.append(
            f"| {title} | {a['tickets']} | {number(a['net'])} | {number(a['return_pct'], '%')} | "
            f"{dd} | {number(b['net'])} | {number(a['without_best_week'])} |"
        )
    return lines


def summary(p, result, model):
    names = {
        "old": "原模型",
        "net": "此前的独立模型",
        "agree": "双模型方向一致且净优势过门槛",
        "filter": "原模型 + GPU 筛选",
        "rejected": "GPU 筛掉的原信号",
    }
    diag = d.d.load_json(ROOT / "replay125/result.json")
    support = model["inputs"]["support"]
    gate = result["gate"]
    lines = [
        "# 原模型找机会，GPU 只做筛选",
        "",
        "历史模拟，未接账户。研究门槛"
        + ("通过，仍需独立前向模拟。" if gate["passed"] else "未通过，保留原模型。"),
        "",
        "## 旧样本复核 · 2024 年 1 至 4 月",
        "",
        "若让此前策略拦下的 125 个信号模拟成交，其中 96 个也由原模型发出。该段只用于诊断，未用于训练和门槛计算。",
        "",
        *table(
            diag["total"],
            {
                "net": "被拦下的全部信号",
                "overlap": "与原模型相交",
                "unique": "仅独立模型出现",
                "old": "原模型全部",
            },
        ),
        "",
        "## 新样本 · 2024 年 7、9、10 月合计",
        "",
        *table(result["total"], names),
        "",
        (
            "各组共用 400 USDT 初始资金，每笔 25 USDT。逐分钟按可清算净值计算最大回撤。"
            "每边手续费 0.10%，滑点 0.15%，压力情景每边滑点 0.30%。表中均为区间结果，空仓不会计成盈利。"
        ),
        "",
        "每个候选持有 4 小时。决策后延迟一分钟按收盘价代理成交，手续费和滑点按假设扣除，未验证历史盘口、延迟分布或真实撮合。",
    ]
    for month, row in result["monthly"].items():
        lines.extend(["", f"### {month}", "", *table(row, names)])
    lines.extend(
        [
            "",
            "## 训练边界与核验",
            "",
            (
                f"- {model['hardware']}，{len(model['members'])} 个固定随机种子，每个 {p['epochs']} 轮。"
                f"导出最大误差 {max(m['max_export_error'] for m in model['members']):.3g}。"
            ),
            (
                f"- 冻结的两个基础模型只使用 2023 年 4 至 12 月训练。二级筛选用 2024 年 5 月至 6 月 15 日的 "
                f"{support['train']} 个候选，分布在 {support['train_blocks']} 个四小时区块。训练标签不跨校准边界。"
            ),
            (
                f"- 6 月 16 至 30 日仅按 {support['calibration']} 个候选的评分下四分位确定门槛 "
                f"{model['cutoff']:.6f}。没有最低成交配额，未按验证期结果回调。"
            ),
            (
                "- 只统计同一八币种分钟面板未找到使用记录的月份，7、9 月有其他周期或基差研究。8 月已有历史夹具，整月排除。"
                "逐月重新预热，月间不填补收益。拟合样本中相邻标签有重叠，不能把交易笔数解释为独立样本数。"
            ),
            "- 原模型与新筛选器使用相同的点预测。研究门槛中的方向准确率和误差检查针对原预测，筛选只改变入选集合。",
            "- 逐月、合并、双成本逐笔账本和解析收益对账均通过。保留组与拒绝组的回撤不能相加。",
        ]
    )
    for level, title in [("base", "基础"), ("stress", "压力")]:
        v = result["comparison"]["total"][level]
        lines.append(
            f"- {title}成本下，筛选相对原模型净额变化 {number(v['net_change'])} USDT。"
            f"按票数等比缩小原模型资金占用后，筛选净额差 {number(v['same_ticket_hours_excess'])} USDT。"
            "这是事后占用量对照。"
        )
    lines.extend(
        [
            "",
            "未通过的检查项为 " + "、".join(gate["reasons"]) if gate["reasons"] else "研究门槛全部通过。",
            "",
            (
                "协议、数据清单与原始记录见同目录 protocol.json、inventory.json、models/model.json、"
                "holdout/result.json、holdout/predictions.npz 和 holdout/cashflows.jsonl。"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    sys.addaudithook(offline)
    t = time.perf_counter()
    p = data.plan()
    frozen = protected()
    check(
        not any(
            (ROOT / name).exists()
            for name in ["holdout", "run.json", "events.jsonl", "finished.json", "comparison.md"]
        )
        and not any((ROOT / "models").iterdir()),
        "experiment already exists",
    )
    ds.save(
        ROOT / "run.json",
        {
            "pid": os.getpid(),
            "started": ds.ms(),
            "receipt": RECEIPT,
            "protocol": data.LOCK,
            "source": frozen,
            "offline": True,
            "promotion": False,
        },
    )
    try:
        torch, room = tr.prepare_cuda()
        event("cuda_ready", gpu=torch.cuda.get_device_name(0), version=str(torch.__version__))
        model = train.fit(torch, room, p, RECEIPT, ROOT / "models", event)
        event("ensemble_sealed", sha256=model)
        check(protected() == frozen, "sources changed before evaluation")
        out = ROOT / "holdout"
        digest = ev.evaluate(p, model, out, event)
        check(
            protected() == frozen
            and ds.digest(out / "result.json") == digest
            and ds.digest(ROOT / "models/model.json") == model,
            "source or result changed",
        )
        r = d.d.load_json(out / "result.json")
        lines = summary(p, r, d.d.load_json(ROOT / "models/model.json"))
        with (ROOT / "comparison.md").open("xb") as f:
            f.write(lines.encode("utf8"))
        record = {
            "completed_ms": ds.ms(),
            "seconds": time.perf_counter() - t,
            "result": digest,
            "model": model,
            "summary": ds.digest(ROOT / "comparison.md"),
            "research_gate": r["gate"]["passed"],
            "protected_inputs_unchanged": True,
            "promotion": False,
            "exit": 0,
        }
        ds.save(ROOT / "finished.json", record)
        event("complete", **record)
    except BaseException as exc:
        event("failed", kind=type(exc).__name__, seconds=time.perf_counter() - t)
        raise


if __name__ == "__main__":
    main()
