"""Run exactly one offline GPU study with immutable controls and a sealed holdout."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from scripts import spot_flow_archives as a
from scripts import spot_flow_eval as evaluation
from scripts import spot_flow_train as train
from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_train as tr
from scripts import spot_regime_archives as ra
from scripts import spot_shadow_data as ds
from scripts.spot_filter_run import offline

ROOT = a.ROOT
check = ds.check
NAMES = {
    "old": "原机会模型",
    "agree": "原双模型",
    "consensus": "成本共识",
    "regime": "上轮市场模型",
    "price": "新模型仅价格",
    "flow": "新模型含量价与费率",
}


def protected():
    b = a.read(ROOT / "before.json")
    for group in ("files", "prior_files"):
        for path, h in b[group].items():
            check(ds.digest(path) == h, "previous source or control changed")
    for job, expected in b["ongoing"].items():
        check(ds.digest(d.d.ROOT / job / "run.json") == expected, "existing observer identity changed")
    for folder, key in [(ra.ROOT, "regime"), (a.OLD, "consensus")]:
        check(
            ds.digest(folder / "models/model.json") == b[key + "_model"]
            and ds.digest(folder / "holdout/result.json") == b[key + "_result"],
            "previous result changed",
        )
    check(ds.digest(ROOT / "inputs/receipt.json") == train.RECEIPT, "changed training receipt")
    return {
        path.as_posix(): ds.digest(path)
        for directory, pattern in (("scripts", "spot_flow*.py"), ("tests", "test_spot_flow*.py"))
        for path in sorted(Path(directory).glob(pattern))
    }


def event(stage, **kwargs):
    row = {"at": ds.ms(), "stage": stage, **kwargs}
    with (ROOT / "events.jsonl").open("ab") as f:
        f.write(ds.encode(row) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    print(row, flush=True)


def n(v):
    return "—" if v is None else f"{v:.4f}"


def summary(p, r, meta):
    verdict = "达到预登记历史研究门槛" if r["passed"] else "未通过盈利验收"
    lines = [
        "# 量价与资金费率双模型复验",
        "",
        f"**{verdict}**。本页只记录历史模拟，不更换前向模型，不触发账户操作。",
        "",
        f"在 {meta['gpu']} 上训练 2 组各 12 个模型。训练 {meta['train_rows']:,} 行，校准 {meta['calibration_rows']:,} 行。两组种子和架构一致，价格对照屏蔽成交、主动买卖与资金费率特征。",
        "",
        "主验证为 2024 年 8 月 14–31 日 UTC，8 月 6 日起用于预热。2023 年 2、3 月仅作辅助验证，旧实验因缺档未评分。可能与项目其他频率研究日历重叠。所有结果均按同一时间网格重算。",
        "",
        "本金 400 USDT，每笔占用 25 USDT。每边手续费 10 bp，滑点假设 15 bp，压力档 30 bp。费率只作市场特征，现货不收付永续资金费。以决策后下一分钟收盘价进入，240 分钟后退出。无真实成交回报。净额、单笔、费用和去周后净额均以 USDT 计。",
        "",
        "## 报价覆盖与成交比较",
        "",
        "| 样本 | 可用时点 / 候选时点 | 盘中缺档排除 | 小时背景不足 | BTC、ETH 资金费事件数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, c in r["coverage"].items():
        lines.append(
            f"| {m} | {c['available']} / {c['grid']} | {c['minute_gap']} | {c['context_gap']} | {c['funding'][0]}、{c['funding'][1]} |"
        )
    lines += [
        "",
        "缺档不填补。完整持有期为事后可评分条件，不能当作可预知的避险信号。不同月份之间没有模拟持仓。合计按时间排序，合计回撤只覆盖入选样本。零成交为未验证。",
    ]
    for label, table in [(m, r["monthly"][m]) for m in p["primary"] + p["secondary"]] + [
        ("全部窗口合计", r["total"])
    ]:
        lines += [
            "",
            f"### {label}",
            "",
            "| 策略 | 笔数 | 毛收益 | 手续费 | 滑点 | 净收益 | 收益率 % | 最大回撤 % | 每笔净额 | 去最佳周净额 | 压力净额 | 压力回撤 % | 压力去周净额 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in p["arms"]:
            row = table[name]
            costs = row["costs"]
            base = row["books"]["signal"]["base"]
            stress = row["books"]["signal"]["stress"]
            after = [(costs[k]["without_best_week"] or {}).get("net") for k in ("base", "stress")]
            cols = [
                base[k] if base["tickets"] else None
                for k in ("gross", "fee", "slip", "net", "return_pct", "drawdown_pct")
            ]
            cols.extend(
                [costs["base"]["net_per_ticket"], after[0], stress["net"], stress["drawdown_pct"], after[1]]
            )
            lines.append(f"| {NAMES[name]} | {base['tickets']} | " + " | ".join(n(x) for x in cols) + " |")
    lines += [
        "",
        "## 同一批原始候选上的预测偏差",
        "",
        "误差以基点计。正偏差表示高估收益。Brier 分数越小越好。空仓按未交易的决策时点计。",
        "",
        "| 模型 | 样本 | 平均绝对误差 | 平均偏差 | 方向 Brier | 方向命中 % | 盘中下跌 Brier | 空仓时点 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in p["arms"]:
        info = r["quality"][name]
        u = info["common"]
        lines.append(
            f"| {NAMES[name]} | {u['n']} | "
            + " | ".join(n(u[k]) for k in ("mae", "bias", "brier", "direction_pct", "dip_brier"))
            + f" | {info['flat_slots']} / {info['slots']} |"
        )
    lines += ["", "## 筛选与归因", ""]
    for scope, q in [*r["by_month"].items(), ("合计", r["quality"])]:
        v = q["flow"]["funnel"]
        lines.append(
            f"- {scope} 从 {v['old']} 个机会，经净盈利概率筛选保留 {v['odds']} 个，压力成本后 {v['cost']} 个，计入盘中下跌缓冲后 {v['risk']} 个。"
        )
    for role, rows in r["changes"].items():
        lines.append(
            f"- 相对{NAMES[role]}，新增 {rows['added']['n']} 笔，新增部分净额 {n(rows['added']['net'])}。拦下 {rows['blocked']['n']} 笔，若执行这部分净额为 {n(rows['blocked']['net'])}。"
        )
    lines += ["", "## 验收结论", ""]
    for group, title in (("primary", "主验证"), ("secondary", "辅助验证"), ("all", "合计")):
        g = r["gates"][group]
        lines.append(
            f"- {title}" + ("通过" if g["passed"] else "未通过，原因代码为 " + "、".join(g["reasons"]))
        )
    lines += [
        "",
        "每个窗口独立起算，另按时序合并。全部账本已逐笔复核，且核对月度与合计、解析成本、分钟路径及删除最佳周后的结果。历史结果不代表未来盈利。",
        "",
        f"模型摘要 SHA-256 为 {r['model']}。同目录下的 holdout/result.json、holdout/cashflows.jsonl 和 holdout/predictions.npz 保存复核数据。",
    ]
    return "\n".join(lines) + "\n"


def main():
    sys.addaudithook(offline)
    check(not sys.argv[1:], "no runtime overrides")
    p = a.plan()
    frozen = protected()
    check(
        not any(
            (ROOT / n).exists()
            for n in (
                "run.json",
                "events.jsonl",
                "sealed.json",
                "holdout",
                "finished.json",
                "comparison.md",
                "failed.json",
            )
        )
        and not any((ROOT / "models").iterdir()),
        "not a fresh run",
    )
    launched = ds.ms()
    ds.save(
        ROOT / "run.json",
        {
            "pid": os.getpid(),
            "started": launched,
            "source": frozen,
            "protocol": a.LOCK,
            "offline": True,
            "receipt": train.RECEIPT,
            "promotion": False,
        },
    )
    start = time.perf_counter()
    try:
        torch, room = tr.prepare_cuda()
        event("cuda_ready", device=torch.cuda.get_device_name(0), torch=str(torch.__version__), members=24)
        model = train.train(p, torch, room, event)
        check(protected() == frozen, "protected files changed during training")
        ds.save(
            ROOT / "sealed.json",
            {"at": ds.ms(), "model": model, "source": frozen, "protocol": a.LOCK, "receipt": train.RECEIPT},
        )
        event("sealed", model=model)
        result = evaluation.evaluate(p, model, event)
        check(protected() == frozen, "protected files changed during evaluation")
        r = a.read(ROOT / "holdout/result.json")
        page = summary(p, r, a.read(ROOT / "models/model.json"))
        with (ROOT / "comparison.md").open("x", encoding="utf-8") as f:
            f.write(page)
        end = {
            "at": ds.ms(),
            "passed": r["passed"],
            "seconds": round(time.perf_counter() - start, 2),
            "exit": 0,
            "model": model,
            "result": result,
            "comparison": ds.digest(ROOT / "comparison.md"),
            "promotion": False,
            "live": False,
        }
        ds.save(ROOT / "finished.json", end)
        event("complete", seconds=end["seconds"], passed=end["passed"])
    except Exception as err:
        ds.save(ROOT / "failed.json", {"at": ds.ms(), "type": type(err).__name__, "live": False})
        event("failed", error=type(err).__name__)
        raise


if __name__ == "__main__":
    main()
