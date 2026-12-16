"""A two-cohort ledger with separately timestamped entry and continuation forecasts."""

from pathlib import Path

from scripts import spot_exitguard_eval as ev
from scripts import spot_exitguard_fit as fit
from scripts import spot_exitguard_policy as policy
from scripts import spot_model_store as store
from scripts.spot_adapt_report import LABELS as ORIGINAL

ROOT = fit.ROOT
check = store.require
LABELS = {**ORIGINAL, "adapt": "波动归一化＋相对弱势"}
for k in policy.PARENTS:
    LABELS[k + "_four"] = LABELS[k] + " · 固定4小时"
    LABELS[k + "_guard"] = LABELS[k] + " · 动态退出"


def fmt(v):
    return "样本不足" if v is None else f"{v:+.5f}"


def render(p, spec, groups):
    passed = all(m["screen_passed"] for m, b in groups.values())
    lines = [
        "# 现货持仓复核 · 4 小时退出还是继续持有",
        "",
        "两组研究筛选通过，仍须独立复验。"
        if passed
        else "盈利验收未通过。两组须分别达标，不能择优或合并样本。未通过项见各组主表 failed。",
        "",
        "主方案沿用独立选币模型 spread 的入场、每笔预算和持仓时钟。另在原模型 peer、原入场加下行风险排序 relay 上复验。固定对照持有 4 小时和 12 小时。动态方案在第 4 小时复核，3 名成员中至少 2 名预测继续持有 8 小时的卖出净额更低，才提前退出。每次决定只用已收盘分钟，均在下一分钟收盘价上计入模拟滑点。卖出后不补仓，不新增或删除入场。",
        "",
        "本金 400 USDT，常规每笔 25，单边手续费 10 基点、滑点 15 基点，压力档滑点 30 基点且保持同一数量。每笔仅收一次往返成本。回撤按持仓期间逐分钟退出净值计算。按 UTC 入场周剔除各自盈利最高周。少于两个有交易的周不评价。两组资产此前未见于本次项目检索，日期均为 2025-10 至 2026-11，复用相同市场周期。补充窗口单独统计，不能叠加。",
        "",
        f"训练更新合计 CUDA {sum(x['steps']['cuda'] for x in spec['members'])} 次、CPU {sum(x['steps']['cpu'] for x in spec['members'])} 次。仅历史研究，不自动上线。",
    ]
    for group, (main, boundary) in groups.items():
        lines.extend(
            [
                "",
                f"## {group} 组 · "
                + "、".join(s for s in main["assets"] if s in p["targets"]),
                "",
                "本组通过研究筛选"
                if main["screen_passed"]
                else f"本组有 {len(main['failed'])} 项未达标。",
            ]
        )
        for label, r in [("主样本", main), ("月初补充样本", boundary)]:
            lines.extend(
                [
                    "",
                    f"### {label} · {r['decisions']} 个时点",
                    "",
                    "|策略|成本|笔数|毛额|手续费|滑点|净额 USDT|净收益率|最大回撤|去最佳周|",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for level, desc in [("base", "常规"), ("stress", "压力")]:
                for k in (
                    *policy.PARENTS,
                    *policy.EXTRA,
                    "rolling",
                    "relative",
                    "adapt",
                ):
                    b = r["books"][k][level]
                    lines.append(
                        f"|{LABELS[k]}|{desc}|{b['tickets']}|{b['gross']:.4f}|{b['fee']:.4f}|{b['slip']:.4f}|{fmt(b['net'])}|{b['return_pct']:.3f}%|{b['drawdown_pct']:.3f}%|{fmt(b['without_best_week'])}|"
                    )
            lines.extend(
                [
                    "",
                    "下表相对同一批入场固定持有 12 小时，使用常规成本。提前卖出仍有可能盈利，单列提前退出造成的由盈转亏。",
                    "",
                    "|动态方案|提前卖出|原本盈利|由盈转亏或持平|扭亏为盈|改善金额|损失金额|净改善|",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for k in policy.PARENTS:
                arm = k + "_guard"
                ef = r["exit_effect"][arm]["base"]
                lines.append(
                    f"|{LABELS[k]}|{ef['early']}|{ef['would_win']}|{ef['turned_loss']}|{ef['rescued']}|{ef['benefit']:.5f}|{ef['sacrifice']:.5f}|{fmt(ef['gain'])}|"
                )
            for other, d in r["exit_paired"]["spread_guard"]["base"].items():
                lines.extend(
                    [
                        "",
                        f"主方案相对{LABELS[other]}净增益 {fmt(d['gain'])} USDT，去掉增益最高周后为 {fmt(d['excluding_strongest'])}。",
                    ]
                )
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
                    path, data=ev.previous.prior.old.old.journal_bytes(items)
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
        "exitguard16-replay",
        "exitguard16-weights",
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
