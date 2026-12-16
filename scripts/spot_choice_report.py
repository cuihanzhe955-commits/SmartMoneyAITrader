"""Cash-aware selection, independent accounting and optional time-of-exit diagnostics."""

from pathlib import Path

from scripts import spot_choice_eval as ev
from scripts import spot_choice_fit as fit
from scripts import spot_model_store as store
from scripts.spot_exitguard_report import LABELS as ORIGINAL
from scripts.spot_exitguard_report import fmt

ROOT = fit.ROOT
check = store.require
LABELS = {
    **ORIGINAL,
    "spread": "旧模型 · 混合预测",
    "solo": "旧模型 · 独立预测",
    "choice_blend": "新模型 · 混合预测",
    "choice": "新模型 · 独立预测（主方案）",
    "choice_four": "新模型 · 4 小时",
    "choice_guard": "新模型 · AI 退出",
}


def render(p, spec, groups):
    passed = all(m["screen_passed"] for m, b in groups.values())
    lines = [
        "# 选币还是现金 · 两组现货历史回测",
        "",
        "两组通过本次研究筛选，仍需独立复验。"
        if passed
        else "盈利验收未通过。两组都须达标，不能择优汇报。请查看 A-result.json 与 B-result.json 中的 failed。",
        "",
        "主方案独立预测每个交易对的 12 小时净收益，训练中将六币与零收益现金比较，并对负净收益额外加权。交易规则仍要求预测收益覆盖双边手续费、滑点和原风险预留。比较旧模型与新模型各自独立预测、与原决策路由各占一半两种方式。保留原风控、单一候选确认和持仓间隔。预测修正只使用已经结算的历史结果。",
        "",
        "两个组共用 2025-10 至 2026-11 的历史时期及 BTC、ETH 背景，评估不同标的间的迁移。每组本金 400 USDT，常规每笔 25。双边手续费各 0.10%，单边模拟滑点常规 0.15%、压力 0.30%，同数量重算。回撤按逐分钟可变现净值计算。各自扣除按 UTC 入场周统计的最佳周净额，不回补。活跃不足两周标注样本不足。补充时点不并入主表。",
        "",
        f"训练成员共执行 CUDA 更新 {sum(x['steps']['cuda'] for x in spec['members'])} 次，CPU 更新 {sum(x['steps']['cpu'] for x in spec['members'])} 次。整个研究不下单、不自动替换运行模型。",
    ]
    for g, (main, boundary) in groups.items():
        lines += [
            "",
            f"## {g} 组 · " + "、".join(s for s in main["assets"] if s in p["targets"]),
            "",
            f"未通过项 {len(main['failed'])} 个。",
        ]
        for tag, r in (("常规时点", main), ("月初补充", boundary)):
            lines += [
                "",
                f"### {tag} · {r['decisions']} 个时点",
                "",
                "|策略|成本|成交|盈利笔数|毛额|手续费|滑点|净额 USDT|回撤|去掉最佳周|",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for level, desc in (("base", "常规"), ("stress", "压力")):
                for name in (
                    "peer",
                    "spread",
                    "solo",
                    "choice_blend",
                    "choice",
                    "choice_four",
                    "choice_guard",
                    "spread_four",
                    "spread_guard",
                ):
                    b = r["books"][name][level]
                    lines.append(
                        f"|{LABELS[name]}|{desc}|{b['tickets']}|{b['wins']}|{fmt(b['gross'])}|{b['fee']:.4f}|{b['slip']:.4f}|{fmt(b['net'])}|{b['drawdown_pct']:.3f}%|{fmt(b['without_best_week'])}|"
                    )
            lines += [
                "",
                "以下依次统计币种与时点组合数、至少有一个候选的时点数、最终成交笔数。误差按基点计，正偏差代表高估涨幅。",
                "",
                "|方案|初始|通过安全检查|覆盖成本|覆盖风险预留|有候选时点|成交|安全样本平均偏差|安全样本绝对误差|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for name, a in r["selection"].items():
                lines.append(
                    f"|{LABELS[name]}|{a['universe']}|{a['safe']}|{a['after_cost']}|{a['after_reserve']}|{a['allowed_times']}|{a['trades']}|{fmt(a['bias_safe_bp'])}|{fmt(a['mae_safe_bp'])}|"
                )
            for key, ef in r["choice_paired"]["base"].items():
                lines += [
                    "",
                    f"主方案相对{LABELS[key]}的常规净增益为 {fmt(ef['gain'])} USDT，去掉两者差距最有利的一周后为 {fmt(ef['excluding_strongest'])}。",
                ]
            for name in ("choice_guard", "spread_guard"):
                ef = r["exit_effect"][name]["base"]
                lines += [
                    "",
                    f"{LABELS[name]}在常规成本下提前卖出 {ef['early']} 笔，提前卖出的正贡献 {ef['benefit']:.5f}，负贡献绝对额 {ef['sacrifice']:.5f}，相对同组 12 小时持有净变化 {fmt(ef['gain'])} USDT。",
                ]
    return ("\n".join(lines) + "\n").encode("utf8")


def save():
    p, spec = fit.validated()
    weights = fit.read(ROOT / "replicas.json")
    check(
        weights["model"] == store.digest(fit.OUT / "model.json"), "model not backed up"
    )
    groups = ev.evaluate()
    check(set(groups) == set(fit.archives.GROUPS), "incomplete panels")
    files = [ROOT / "archives.json", ROOT / "replicas.json"]
    for path, _ in fit.archives.inventory(p).values():
        if path.parent == store.safe_path(ROOT / "public"):
            files.extend(
                [
                    path.relative_to(Path.cwd()),
                    fit.archives.arch._sidecar(path).relative_to(Path.cwd()),
                ]
            )
    check(len(files) == 338, "archive count mismatch")
    summary = {}
    receipts = {}
    for group, (main, extra) in groups.items():
        summary[group] = (main[0], extra[0])
        receipts[group] = {}
        for (result, logs, trace, values, reviews), kind in [
            (main, "result"),
            (extra, "boundary"),
        ]:
            prefix = group + "-" + kind + "-"
            for part, items in (("tickets", logs), ("choices", trace)):
                path = ROOT / (prefix + part + ".jsonl")
                store.publish_file(
                    path, data=ev.old.previous.prior.old.old.journal_bytes(items)
                )
                files.append(path)
                result[part + "_sha"] = store.digest(path)
            for part, items in (("forecast", values), ("review", reviews)):
                path = ROOT / (prefix + part + "s.npz")
                result[part + "_sha"] = fit.previous.base.export.publish_npz(
                    path, items
                )
                files.append(path)
            result.update(
                model=weights["model"],
                parent=weights["receipt"],
                plan=store.digest(ROOT / "protocol.json"),
                archive=store.digest(ROOT / "archives.json"),
                group=group,
            )
            path = ROOT / (group + "-" + kind + ".json")
            store.publish_file(path, data=store.encode(result))
            check(store.encode(fit.read(path)) == store.encode(result), "report drift")
            receipts[group][kind] = store.digest(path)
            files.append(path)
    for kind in ("result", "boundary"):
        path = ROOT / (kind + ".json")
        store.publish_file(
            path,
            data=store.encode(
                {
                    "groups": {k: v[kind] for k, v in receipts.items()},
                    "execution": "none",
                    "promotion": False,
                    "screen_passed": all(
                        m["screen_passed"] for m, b in summary.values()
                    )
                    if kind == "result"
                    else None,
                }
            ),
        )
        files.append(path)
    report = ROOT / "REPORT.md"
    store.publish_file(report, data=render(p, spec, summary))
    check(fit.validated()[0] == p, "plan drift during replay")
    receipt = fit.extend(
        weights["receipt"],
        "choice16-replay",
        "choice16-weights",
        files + [report],
    )
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "result": store.digest(ROOT / "result.json"),
                "boundary": store.digest(ROOT / "boundary.json"),
                "report": store.digest(report),
                "receipt": receipt,
                "groups": receipts,
                "verified": True,
                "execution": "none",
                "promotion": False,
                "diagnostic_only": False,
            }
        ),
    )
    print("both disjoint asset groups verified", receipt, flush=True)
