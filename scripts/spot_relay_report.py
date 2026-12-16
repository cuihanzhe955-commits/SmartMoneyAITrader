"""Append-only research results, no model promotion or live side effects."""

from pathlib import Path

from scripts import spot_relay_eval as ev

ROOT = ev.ROOT
store = ev.store
fit = ev.fit
read = ev.read
check = ev.check
LABELS = {
    "peer": "原模型",
    "tide": "上轮新模型",
    "router": "自动择模",
    "support": "仅增加单币确认",
    "spread_raw": "新预测与排序，不加确认",
    "spread": "新预测与排序＋单币确认",
    "rank_only": "原入场＋上轮排序",
    "relay": "原入场＋下行风险排序",
}


def fmt(x):
    return "样本不足" if x is None else f"{x:.5f}"


def render(p, spec, r, recent):
    rows = ["# 12 小时现货回测 · 固定入场时点，比较选币净贡献", ""]
    if recent:
        rows.extend(
            [
                (
                    "只核查 2026-12-15 UTC 20:00 一次判断，成交路径延伸至 12 月 16 日 08:00 这一分钟结束。"
                    "使用已关闭的币安历史分钟数据，原始响应保存本地 SHA-256，无官方压缩包校验和。"
                    "只作补充，同一方法最多一笔，不并入主样本，不能验证持续盈利。"
                ),
                "",
            ]
        )
    else:
        rows.extend(
            [
                "主方案只更改原模型多候选时的选币顺序。入场时间、实际扣款、出场时间和原始风控标准按笔对齐。其余方案只作对照。"
                + (
                    "研究筛选条件均满足，仍需独立时间复验。"
                    if r["screen_passed"]
                    else "未通过本轮研究筛选。"
                ),
                "",
                "样本为 2025-10 至 2026-11 的 "
                + "、".join(p["targets"])
                + "。BTC 与 ETH 只作市场背景。"
                "与上轮日历重叠，属于跨标的验证。所有标的按同一时间网格对照，"
                "每月前段预热，持仓须在月内结束。行情取自[币安公开历史归档](https://github.com/binance/binance-public-data)，按文件核对校验和。",
                "",
                f"决策时点 {r['decisions']} 个。训练使用 {len(spec['members'])} 个随机种子，已保存权重和优化器检查点。"
                + f"实际 CUDA 更新 {sum(z['steps']['cuda'] for z in spec['members'])} 次，CPU 更新 {sum(z['steps']['cpu'] for z in spec['members'])} 次。",
                "",
            ]
        )
    rows += [
        (
            "初始 400 USDT，单次基础预算 25 USDT。双边各收手续费 0.10%，每边滑点常规 0.15%、压力 0.30%。"
            "持仓 12 小时，不重叠。回撤按逐分钟可退出净值计算。成交价格和费用为模拟假设，不承诺实际可成交。"
        ),
        "",
        "|方法|档位|成交|单币入场|毛额|手续费|滑点|净额 USDT|净收益 %|最大回撤 %|剔除最佳周后|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in ("base", "stress"):
        for key, name in LABELS.items():
            arm = r["books"][key]
            b = arm["books"][level]
            vals = [
                fmt(b[k])
                for k in (
                    "gross",
                    "fee",
                    "slip",
                    "net",
                    "return_pct",
                    "drawdown_pct",
                    "without_best_week",
                )
            ]
            rows.append(
                f"|{name}|{'常规' if level == 'base' else '压力'}|{b['tickets']}|{arm['solo']}|"
                + "|".join(vals)
                + "|"
            )
    if not recent:
        rows += [
            "",
            (
                "最佳周按各自决策所在的 UTC ISO 周划分，删除后不补成交。少于两个成交周时不作结论。"
                "同一周剔除后的对照值另存于 result.json 的 paired 字段。"
            ),
            "",
            "|方法|市场方向命中率|单币涨幅误差（基点）|能否覆盖成本的分类准确率|合格候选|允许入场的时点|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, name in LABELS.items():
            a = r["books"][k]
            rows.append(
                f"|{name}|{a['direction']:.2%}|{a['mae_bp']:.2f}|{a['cost_accuracy']:.2%}|{a['approved']}|{a['opportunities']}|"
            )
        rows += [
            "",
            "## 主方案逐月结果",
            "",
            "|月份|原模型净额|主方案成交笔数|主方案净额|回撤 %|压力净额|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for month, z in r["months"].items():
            a = z["relay"]["base"]
            rows.append(
                f"|{month}|{fmt(z['peer']['base']['net'])}|{a['tickets']}|{fmt(a['net'])}|{fmt(a['drawdown_pct'])}|{fmt(z['relay']['stress']['net'])}|"
            )
        rows += [
            "",
            "## 同时点选币增量",
            "",
            f"较原模型改选 {r['books']['relay']['changed']} 笔。改选前后净额逐笔保存在 tickets.jsonl。",
            "",
            "|档位|参照|净增益 USDT|剔除增益最大周后|净额变化周数|",
            "|---|---|---:|---:|---:|",
        ]
        for level, label in (("base", "常规"), ("stress", "压力")):
            for key, q in r["paired"][level].items():
                rows.append(
                    f"|{label}|{LABELS[key]}|{fmt(q['gain'])}|{fmt(q['gain_without_strongest_week'])}|{q['changed_weeks']}|"
                )
        rows += [
            "",
            "新排序的训练目标把持有期间超出期末亏损的最大不利变动按四分之一折扣；这只影响训练标签。账本按实际历史价格、模拟费率与滑点结算。收益预测和入场仍来自原模型，因此市场方向与预测误差和原模型相同。",
            "",
            f"未达到的检查项共 {len(r['failed'])} 项，详见 result.json 中的 failed。研究结果不用于自动替换现有模型。",
        ]
    rows += [
        "",
        (
            "单币确认只在一个候选获准时使用，依赖另外五个币的预测均值与多数上涨概率。"
            "历史择模使用已满 721 分钟的实际结果。预测模型不读取未来价格，不访问账户。"
        ),
        "",
    ]
    return "\n".join(rows).encode("utf8")


def save(recent=False):
    p, spec, weights = ev.retained()
    prefix = "day-" if recent else ""
    if recent:
        result, logs, trace, values = ev.recent()
        parent = read(ROOT / "verified.json")["receipt"]
        previous = "relay16-replay"
        family = "relay16-recent"
        inputs = fit.day.retained(p)
    else:
        result, logs, trace, values = ev.evaluate()
        parent = weights["receipt"]
        previous = "relay16-weights"
        family = "relay16-replay"
        inputs = [ROOT / "archives.json"]
        for path, _ in fit.archives.inventory(p).values():
            if path.parent == store.safe_path(ROOT / "public"):
                inputs.extend(
                    [
                        path.relative_to(Path.cwd()),
                        fit.archives.arch._sidecar(path).relative_to(Path.cwd()),
                    ]
                )
        check(len(inputs) == 169, "monthly source binding")
    files = []
    for name, items in (("tickets", logs), ("choices", trace)):
        path = ROOT / (prefix + name + ".jsonl")
        store.publish_file(path, data=ev.old.old.journal_bytes(items))
        result[name + "_sha"] = store.digest(path)
        files.append(path)
    output = ROOT / (prefix + "forecasts.npz")
    result["forecast_sha"] = fit.previous.base.export.publish_npz(output, values)
    files.append(output)
    result.update(
        parent=parent,
        model=weights["model"],
        plan=store.digest(ROOT / "protocol.json"),
        archive=store.digest(inputs[0]),
        reconciled=True,
    )
    doc = ROOT / ("DAY.md" if recent else "REPORT.md")
    path = ROOT / (prefix + "result.json")
    store.publish_file(path, data=store.encode(result))
    store.publish_file(doc, data=render(p, spec, result, recent))
    check(
        store.encode(read(path)) == store.encode(result) and fit.validated()[0] == p,
        "result readback",
    )
    files.extend([path, doc])
    marker = ROOT / ("verified.json" if recent else "replicas.json")
    receipt = fit.extend(parent, family, previous, files + inputs + [marker])
    store.publish_file(
        ROOT / (prefix + "verified.json"),
        data=store.encode(
            {
                "result": store.digest(path),
                "report": store.digest(doc),
                "receipt": receipt,
                "verified": True,
                "execution": "none",
                "promotion": False,
                "diagnostic_only": recent,
            }
        ),
    )
    print(
        "verified",
        family,
        "decisions",
        result["decisions"],
        "receipt",
        receipt,
        flush=True,
    )
