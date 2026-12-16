"""Single-use, offline, low-priority GPU training and sealed holdout. No deployment."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_train as tr
from scripts import spot_regime_archives as archives
from scripts import spot_regime_data as data
from scripts import spot_regime_eval as ev
from scripts import spot_regime_train as train
from scripts import spot_shadow_data as ds
from scripts.spot_consensus_run import n
from scripts.spot_filter_run import offline

ROOT = archives.ROOT
RECEIPT = "d63f0c3ec06555e924ea63d21204732d1e99dcd439ddb9f544383cc50812292f"
check = ds.check
NAMES = {
    "old": "原机会模型",
    "agree": "原双模型共识",
    "consensus": "上轮成本共识",
    "raw": "市场环境模型，校准前",
    "regime": "市场环境模型，校准后",
}
STATES = {"-1": "下跌", "0": "震荡", "1": "上涨"}


def protected():
    b = d.d.load_json(ROOT / "before.json")
    for group in ("files", "prior_files"):
        for file, digest in b[group].items():
            check(ds.digest(Path(file)) == digest, "previous source or protected file changed")
    for job, digest in b["ongoing"].items():
        check(ds.digest(d.d.ROOT / job / "run.json") == digest, "observer state changed")
    check(
        ds.digest(archives.old.ROOT / "holdout/result.json") == b["consensus_result"]
        and ds.digest(archives.old.ROOT / "models/model.json") == b["consensus_model"],
        "control changed",
    )
    return {f.as_posix(): ds.digest(f) for f in sorted(Path("scripts").glob("spot_regime*.py"))}


def event(stage, **fields):
    record = {"stage": stage, "at": ds.ms(), **fields}
    with (ROOT / "events.jsonl").open("ab") as log:
        log.write(ds.encode(record) + b"\n")
        log.flush()
        os.fsync(log.fileno())
    print(record, flush=True)


def table(r, level):
    lines = [
        "| 方案 | 笔数 / 时点 | 手续费及滑点 | 净收益 | 单笔净收益 | 收益率 | 最大回撤 | 去最佳周净收益 | 去最佳周回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in NAMES.items():
        book = r[key]["books"]["signal"][level]
        costs = r[key]["costs"][level]
        rest = costs["without_best_week"] or {}
        cells = [
            title,
            f"{book['tickets']} / {book['groups']}",
            n(book["fee"] + book["slip"]),
            n(book["net"]),
            n(costs["net_per_ticket"], "", 4),
            n(book["return_pct"], "%"),
            n(book["drawdown_pct"], "%"),
            n(rest.get("net")),
            n(rest.get("drawdown_pct"), "%"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def summary(r, q, m):
    grade = "研究门槛通过，仍需独立前向验证。" if r["gate"]["passed"] else "未通过研究验收，保留原模型。"
    lines = [
        "# 市场环境与涨幅预测 · 八币现货历史验证",
        "",
        grade,
        "",
        (
            f"{m['gpu']} 完成 45 个网络的训练。市场环境预训练使用 {q['hours']:,} 个小时窗口，"
            f"八币训练 {m['rows']:,} 行，校准 {m['calibration_rows']:,} 行。各行可能共享同一时段。"
        ),
        "",
        "## 2021 年第四季度 · 单位 USDT",
        "",
        *table(r["total"], "base"),
        "",
        "### 滑点翻倍",
        "",
        *table(r["total"], "stress"),
        "",
        (
            "每组初始资金 400，每笔 25。基础成本为每边 0.10% 手续费与 0.15% 滑点，压力档为每边 0.30% 滑点。"
            "延迟一分钟按历史收盘价模拟入场，持有四小时。按每分钟清算价值计算回撤。空仓或有效周不足用横线表示。"
        ),
        "",
        "## 同一批原模型候选的预测偏差",
        "",
        "按基点比较预测涨幅与实际涨幅，100 基点等于 1%。平均偏差为正表示高估。",
        "",
        "| 预测 | 候选数 | 预测均值 | 实际均值 | 平均偏差 | 平均绝对误差 | 高估比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, v in r["quality"]["common"]["legacy_candidates"].items():
        cells = [
            NAMES[arm],
            str(v["n"]),
            n(v["predicted"]),
            n(v["realized"]),
            n(v["bias"]),
            n(v["mae"]),
            n(v["over_pct"], "%"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## 分市场环境看基础净额",
            "",
            "| 环境 | 验证时点 | 预训练小时 | 涨幅校准系数 | 上轮成本共识 | 校准前 | 校准后 | 校准后交易数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in STATES.items():
        g = r["quality"]["states"][key]
        cells = [
            label,
            str(g["timestamps"]),
            str(q["states"][key]),
            n(m["coeff"]["slopes"][key]),
            *[n(g["arms"][a]["net"]) for a in ("consensus", "raw", "regime")],
            str(g["arms"]["regime"]["n"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    for month, rec in r["monthly"].items():
        cv = r["coverage"][month]
        lines.extend(
            [
                "",
                f"## {month}",
                "",
                (
                    f"固定网格 {cv['grid']} 个时点，可用 {cv['available']} 个。分钟档缺失排除 {cv['minute_excluded']} 个，"
                    f"市场历史不足另排除 {cv['history_excluded']} 个。"
                ),
                "",
                *table(rec, "base"),
            ]
        )
    lines.extend(
        [
            "",
            "## 审核说明",
            "",
            (
                "- 时间均为 UTC。2018 年 1 月至 2020 年 9 月用 BTC 和 ETH 小时线预训练，市场方向来自预测前七日的标准化累计变化。"
                "最近一次引用的完整小时收盘至少比决策时间早 15 分钟。"
            ),
            (
                "- 2020 年 10 月至 2021 年 7 月用同一批分钟信号重训全部现货模型。2021 年 8、9 月只用于约束正向预测幅度。"
                "原文件保留，后期权重没有用于早期回测。"
            ),
            "- 2021 年 10 至 12 月只用于验证。同批八币分钟实验未查到这些月份的使用记录，其他日线或周线研究可能有日期重叠。",
            (
                "- 数据来自[币安公开归档](https://github.com/binance/binance-public-data)。校验每份压缩包的 SHA-256。"
                "跳过跨缺口、时钟异常或不完整的窗口，所有对照使用相同的有效决策时点。未填补价格或虚构成交。"
            ),
            (
                "- 按各方案、各成本档独立识别表现最好的 UTC 入场周，去掉该周后重新核对现金流和回撤。"
                "若所有周都亏损，去掉的是亏损最小的一周。"
            ),
            "- 只使用离线历史价格。未用永续资金费、账户数据或实时订单。模拟成交不代表实际撮合，本轮没有自动替换运行模型。",
            (
                "- 可核验文件包括 protocol.json、inventory.json、inputs/receipt.json、models/model.json、holdout/result.json、"
                "holdout/predictions.npz 和 holdout/cashflows.jsonl。"
            ),
            "",
            "未通过项为 " + "、".join(r["gate"]["reasons"])
            if r["gate"]["reasons"]
            else "所有预定研究门槛均通过。",
        ]
    )
    return "\n".join(lines) + "\n"


def wait_for_inputs(limit=7200):
    ready = ROOT / "downloaded.json"
    began = time.monotonic()
    if not ready.exists():
        event("waiting_for_verified_archives", missing=216 - len(list((ROOT / "public").glob("*.zip"))))
    while not ready.exists():
        if (ROOT / "download-blocked.json").exists() or time.monotonic() - began >= limit:
            event("incomplete_data_no_score")
            return False
        time.sleep(8)
    record = d.d.load_json(ready)
    check(
        record.get("ok") is True
        and record["protocol"] == archives.LOCK
        and record["manifest"] == ds.digest(ROOT / "inventory.json"),
        "not verified",
    )
    return True


def main():
    sys.addaudithook(offline)
    check(sys.argv[1:] in ([], ["--evaluate-only"]), "unsupported argument")
    p = archives.plan()
    frozen = protected()
    q = data.receipt(p, RECEIPT)
    check(
        not any((ROOT / n).exists() for n in ("holdout", "finished.json", "comparison.md")), "already scored"
    )
    if sys.argv[1:]:
        sealed = d.d.load_json(ROOT / "sealed.json")
        check(
            sealed["source"] == frozen
            and sealed["receipt"] == RECEIPT
            and (ROOT / "downloaded.json").exists(),
            "do not resume on changed inputs",
        )
        check((ROOT / "pending.json").exists(), "no pending evaluation")
        model = sealed["model"]
        ds.save(ROOT / "evaluation-started.json", {"at": ds.ms(), "model": model})
    else:
        check(
            not any((ROOT / n).exists() for n in ("run.json", "events.jsonl", "sealed.json"))
            and not any((ROOT / "models").iterdir()),
            "already started",
        )
        ds.save(
            ROOT / "run.json",
            {
                "pid": os.getpid(),
                "started": ds.ms(),
                "protocol": archives.LOCK,
                "source": frozen,
                "receipt": RECEIPT,
                "offline": True,
                "promotion": False,
            },
        )
        t = time.perf_counter()
        torch, room = tr.prepare_cuda()
        event("cuda_ready", device=torch.cuda.get_device_name(0), torch=str(torch.__version__), members=45)
        model = train.train_all(p, torch, room, RECEIPT, event)
        check(protected() == frozen, "changed during fit")
        sealed = {
            "source": frozen,
            "model": model,
            "receipt": RECEIPT,
            "seconds": time.perf_counter() - t,
            "at": ds.ms(),
        }
        ds.save(ROOT / "sealed.json", sealed)
        event("frozen_before_scoring", model=model, seconds=sealed["seconds"])
    if not wait_for_inputs():
        ds.save(
            ROOT / "pending.json",
            {"model": model, "at": ds.ms(), "complete": False, "reason": "missing_archive"},
        )
        return 3
    check(protected() == frozen, "source changed")
    event("scoring_started", months=p["primary"])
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
        "ledger",
    )
    report = summary(r, q, d.d.load_json(ROOT / "models/model.json"))
    with (ROOT / "comparison.md").open("xb") as file:
        file.write(report.encode("utf8"))
    record = {
        "at_ms": ds.ms(),
        "result": result,
        "model": model,
        "training_seconds": sealed["seconds"],
        "summary": ds.digest(ROOT / "comparison.md"),
        "research_gate": r["gate"]["passed"],
        "protected_inputs_unchanged": True,
        "promotion": False,
        "offline": True,
        "exit": 0,
    }
    ds.save(ROOT / "finished.json", record)
    event("complete", **record)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        if (ROOT / "run.json").exists() and d.d.load_json(ROOT / "run.json")["pid"] == os.getpid():
            event("failed", kind=type(exc).__name__)
        raise
    sys.exit(code)
