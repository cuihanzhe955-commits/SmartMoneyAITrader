"""Write a Chinese comparison only after exact offline re-read, then replicate."""

from pathlib import Path

from scripts import spot_anchor_eval as ev
from scripts import spot_anchor_fit as fit
from scripts import spot_model_backup as backup
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_swing_report as old
from scripts import spot_tail_data as d

ROOT = fit.ROOT
check = store.require
fmt = old.fmt
pct = old.pct
LABELS = {"static": "新模型固定预测", "adaptive": "新模型延迟纠偏"}


def report(p, r):
    baseline = r["baseline"]
    arms = r["challengers"]
    failures = r["verdict"]["failures"]
    a = d.read(ROOT / "diagnosis.json")
    study = arms["adaptive"]
    q = study["metrics"]
    b = study["books"]["base"]["book"]
    text = [
        "# 12 小时收益预测 · 大盘与单币分开建模",
        "",
        "**通过本轮离线门槛，未启用交易。**"
        if not failures
        else "**未通过本轮盈利验收。保留原模型，所有结果仅用于离线研究。**",
        "",
        f"预先指定的延迟纠偏方案共 {b['tickets']} 笔，常规成本后净额 {fmt(b['net'])} USDT，最大回撤 {fmt(b['drawdown_pct'])}%，去掉最佳周后净额 {fmt(b['without_best_week'])} USDT。零成交不算盈利。",
        "",
        "## 为什么改模型",
        "",
        f"旧面板中，原 12 小时模型的入选交易平均预测 {fmt(a['selected']['forecast_bp'])} 基点，实际平均变动 {fmt(a['selected']['mean_bp'])} 基点。原固定校准平均提高了 {fmt(a['selected']['correction_bp'])} 基点。只移除这项上调，事后回放仍亏损。诊断没有计入本轮新样本。",
        "新模型单独预测六币的平均涨跌和每个币的相对表现。固定版不沿用训练期的价格偏移。延迟纠偏版仅在过度乐观时下调，权重始终冻结。",
        "",
        "## 历史复验范围",
        "",
        f"2025 年 10 月至 2026 年 11 月，标的为 {'、'.join(p['targets'])}。BTC、ETH 只作市场背景。六个标的在本次检索的历史存档及研究方案中均未见，但日期与其他资产的研究重合。属于跨标的历史复验，不是独立的未来市场验证。",
        "使用[币安公开分钟归档](https://github.com/binance/binance-public-data)，核对官方校验和与 UTC 分钟完整性。每月独立使用 72 小时历史预热，按四小时一次的时点做决策。下一分钟收盘价模拟买入，持有 12 小时，持仓期间不叠加。原 4 小时对照沿用先前执行规则。",
        "起始 400 USDT，每笔常规档含买入成本 25 USDT，双边分别收取 0.10% 手续费，单边滑点常规档 0.15%、压力档 0.30%。压力档保持相同交易数量。费用是固定回测假设，未接账户或实盘。按每分钟可清算净值计算最大回撤。",
        "",
        "## 交易与成本",
        "",
        "|方案|档位|笔数|净额 USDT|净收益 %|最大回撤 %|每笔净额|去掉最佳周净额|去掉后回撤 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in p["arms"] + p["long_arms"] + p["challengers"] + ["basket"]:
        for level in ("base", "stress"):
            if name in p["arms"]:
                row = baseline["short"][name][level]
                title = old.NAMES[name]
            elif name in p["long_arms"]:
                row = baseline["long"][name][level]["book"]
                title = "上一轮 12h 模型" if name == "swing" else old.NAMES[name]
            elif name == "basket":
                row = study["books"][level]["basket"]
                title = "纠偏版同刻等额六币篮子"
            else:
                row = arms[name]["books"][level]["book"]
                title = LABELS[name]
            removed = row.get("excluded_best_week") or {}
            text.append(
                "|"
                + "|".join(
                    [
                        title,
                        "常规" if level == "base" else "压力",
                        str(row["tickets"]),
                        *map(
                            fmt,
                            [
                                row["net"],
                                row["return_pct"],
                                row["drawdown_pct"],
                                row["mean"],
                                row["without_best_week"],
                                removed.get("drawdown_pct"),
                            ],
                        ),
                    ]
                )
                + "|"
            )
    text += [
        "",
        "最佳周按 UTC 决策时间的 ISO 年周汇总。移除该周的原始成交后重算，未补入因持仓而跳过的信号。活跃周不足两周时不报告剔除值。",
        "",
        f"主方案毛额 {fmt(b['gross'])}，手续费 {fmt(b['fee'])}，滑点 {fmt(b['slip'])} USDT。去掉最佳一笔后净额 {fmt(b['without_best_ticket'])}，去掉最赚钱的币后净额 {fmt(study['books']['base']['without_best_asset'])}。同一批入场若只持有 4 小时，净额 {fmt(study['books']['base']['same_entry_4h']['net'])} USDT。",
        "",
        "## 预测质量",
        "",
        "|方案|全部 MAE 基点|平均偏差基点|方向准确率|入选预测基点|入选实际基点|极端风险识别率|风险 Brier|市场分类准确率|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in [
        ("上一轮 12h 模型", baseline["metrics"]),
        *((LABELS[k], arms[k]["metrics"]) for k in p["challengers"]),
    ]:
        text.append(
            "|"
            + "|".join(
                [
                    label,
                    fmt(m["mae"]),
                    fmt(m["bias"]),
                    pct(m["direction"]),
                    fmt(m["chosen_forecast_bp"]),
                    fmt(m["chosen_real_bp"]),
                    pct(m["risk"]["recall"]),
                    fmt(m["risk"]["brier"]),
                    pct(m["market"]["accuracy"]),
                ]
            )
            + "|"
        )
    text += [
        "",
        f"全部 {q['eligible']} 行候选中，主方案预测扣费后有优势的 {q['positive_net']} 行，扣除风险余量后 {q['positive_margin']} 行，通过全部风控 {q['safe_margin']} 行，按时点选优后 {q['selected']} 次，最终模拟成交 {q['traded']} 笔。",
        f"市场纠偏仅使用过去 28 天已经完成的 UTC 04、16 时信号。每个时点以六币平均预测误差计算，最早在决策后第 721 分钟可知，按实际决策时钟再延后到下一检查点。原始价格预测平均下调 {fmt(q['average_debit_bp'])} 基点。没有使用测试期未来数据更新模型权重。",
        "",
        "## 分月对照（常规净额 USDT）",
        "",
        "|月份|原联合过滤 4h|上一轮 12h|固定预测 12h|延迟纠偏 12h|纠偏笔数|纠偏最大回撤 %|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for month, m in r["monthly"].items():
        base = baseline["monthly"][month]
        book = m["adaptive"]["books"]["base"]["book"]
        text.append(
            "|"
            + "|".join(
                [
                    month,
                    fmt(
                        base["short"]["joint"]["books"]["signal"]["base"]["net"] or 0.0
                    ),
                    fmt(base["long"]["swing"]["base"]["book"]["net"]),
                    fmt(m["static"]["books"]["base"]["book"]["net"]),
                    fmt(book["net"]),
                    str(book["tickets"]),
                    fmt(book["drawdown_pct"]),
                ]
            )
            + "|"
        )
    text += [
        "",
        "## 核验与证据",
        "",
        f"未通过 {len(failures)} 项检查。完整门槛见 protocol.json，逐项结果见 result.json。按原始归档重建分钟价格和时间，复算交易、费用与回撤。各月抽查截断行情后的预测一致性，所有决策时点还以独立算法核对延迟纠偏。",
        "short.jsonl 和 long.jsonl 保存对照交易。challengers.jsonl 保存两种新模型及对应成本档的逐笔明细。feedback.jsonl 保存当时可用的历史样本数和校正量。12 小时标签在每 4 小时的观测网格上存在重叠，不按独立样本解读。",
        "",
    ]
    return "\n".join(text).encode("utf-8")


def verify():
    p, r, files = ev.recheck()
    store.publish_file(ROOT / "REPORT.md", data=report(p, r))
    summary = {
        "reconciled": True,
        "result": store.digest(ROOT / "result.json"),
        "passed": r["verdict"]["passed"],
        "promotion": False,
        "live": False,
        "execution": "none",
        "report": store.digest(ROOT / "REPORT.md"),
    }
    store.publish_file(ROOT / "verified.json", data=store.encode(summary))
    stage = "anchor15-validation"
    paths = [
        ROOT / k
        for k in (
            "before.json",
            "forecasts.npz",
            "result.json",
            "short.jsonl",
            "long.jsonl",
            "challengers.jsonl",
            "feedback.jsonl",
            "verified.json",
            "REPORT.md",
            "archives.json",
            "replicas.json",
            "test-proof.json",
        )
    ]
    previous = d.read(ROOT / "replicas.json")["receipt"]
    family = "anchor15-weights"
    for path, _ in files.values():
        if path.parent == store.safe_path(ROOT / "public"):
            paths.extend(
                (
                    path.relative_to(Path.cwd()),
                    ev.archives.arch._sidecar(path).relative_to(Path.cwd()),
                )
            )
    check(
        len(set(paths)) == len(paths)
        and len([z for z in paths if z.suffix == ".zip"]) == 84,
        "bad archive binding",
    )
    receipt = fit.inputs_parent(previous, stage, family, sorted(paths))
    a, b = backup.open_pair()
    book = release.checked_release(a, receipt)
    check(
        book == release.checked_release(b, receipt) and a.root.drive != b.root.drive,
        "vault readback",
    )
    version = book[stage]["version"]
    check(
        a.verify(version) == b.verify(version)
        and set(a.manifest(version)["files"]) == {z.as_posix() for z in paths},
        "missing backup",
    )
    info = {
        "receipt": receipt,
        "previous": previous,
        "family": stage,
        "version": version,
        "verified": True,
        "drives": [a.root.drive, b.root.drive],
        "new_files": len(paths),
        "execution": "none",
        "profit_gate": summary["passed"],
        "promoted": False,
        "report": summary["report"],
    }
    store.publish_file(ROOT / "research-receipt.json", data=store.encode(info))
    print("reconciled and backed up", info, flush=True)
