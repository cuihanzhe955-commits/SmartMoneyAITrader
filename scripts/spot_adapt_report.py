"""Append-only reports for the matched veto experiment, with no promotion path."""

from pathlib import Path

from scripts import spot_adapt_eval as ev
from scripts import spot_adapt_fit as fit
from scripts import spot_adapt_policy as policy
from scripts import spot_model_store as store
from scripts.spot_relay_report import LABELS as ORIGINAL

ROOT = fit.ROOT
check = store.require
LABELS = {
    **ORIGINAL,
    "quality_peer": "原模型＋弱市过滤",
    "quality": "新选币＋原弱市过滤",
    "rolling": "滚动市场门槛",
    "relative": "单币相对弱势",
    "adapt": "波动归一化＋相对弱势（主方案）",
}


def fmt(x):
    return "样本不足" if x is None else f"{x:+.5f}"


def render(p, spec, main, extra):
    lines = [
        "# 12 小时现货研究 · 旧过滤器与自适应门槛对照",
        "",
        "研究筛选通过，仍须独立复验。"
        if main["screen_passed"]
        else "未通过盈利验收，完整未通过项见 result.json 的 failed。",
        "",
        "研究资产为 "
        + "、".join(p["targets"])
        + "。BTC、ETH 只作背景。使用币安公开分钟历史文件和官方校验和。标的是新增样本，2025 年 10 月至 2026 年 11 月的日历部分已用过。上市时长和可得性筛选也会影响代表性。",
        "",
        "三个候选沿用原入场、新选币和原弱市过滤。只取消已选交易，不补单。每个成员只看此前 28 天中至少 42 个观测点，排除当前点。滚动市场用六币预测中位数，单币相对弱势用该币相对当时中位数的差值。须同时低于过往下四分位和零，且该币的预测值为负。至少两名成员符合时拦截。",
        "",
        "市场门槛与单币相对弱势沿用上一轮模型。主方案重新训练，目标是未来 12 小时扣成本净收益除以入场时已知的波动尺度，乘以 250 并限制在 ±1250 内。此分数不代表可赚取的基点。账本按历史成交路径独立算盈亏。每笔基础预算 25 USDT，初始 400 USDT，双边各收手续费 0.10%，单边滑点常规 0.15%、压力 0.30%。逐分钟按可退出净值计算回撤。所有成本都是模拟假设。",
        "",
        "三个训练成员合计 CUDA 更新 "
        + str(sum(x["steps"]["cuda"] for x in spec["members"]))
        + " 次，CPU 更新 "
        + str(sum(x["steps"]["cpu"] for x in spec["members"]))
        + " 次。取新数据前冻结权重和规则，分位门槛只依据已出现的预测更新。",
        "",
        "最佳周按入场决策所在 UTC ISO 周分别剔除，不回填交易。剔除增益最大周指同一周同时从两组中去掉。保留交易不足两周时不评价剔除后的收益。",
    ]
    for title, r in [("原时间网格", main), ("月初补充检验", extra)]:
        lines += ["", f"## {title} · {r['decisions']} 个时点", ""]
        if r is extra:
            lines.extend(
                [
                    "使用上月最后 76 小时预热，单独统计 13 个月初各 16 个时点。持仓收益区间与主表不重叠，市场环境和输入历史仍然相关。两张表不可相加。",
                    "",
                ]
            )
        lines += [
            "|策略|成本|成交|毛额|手续费|滑点|净额 USDT|净收益率|最大回撤|去掉最佳周后|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for level, desc in [("base", "常规"), ("stress", "压力")]:
            for k in policy.NAMES:
                z = r["books"][k][level]
                lines.append(
                    f"|{LABELS[k]}|{desc}|{z['tickets']}|{z['gross']:.4f}|{z['fee']:.4f}|{z['slip']:.4f}|{fmt(z['net'])}|{z['return_pct']:.3f}%|{z['drawdown_pct']:.3f}%|{fmt(z['without_best_week'])}|"
                )
        lines += [
            "",
            "|对照|过滤笔数|误拦盈利笔数|被拦交易原净额|省下的费用和滑点|保留比例|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in (*policy.fixed.PAIRS, *policy.EXTRA):
            f = r["filtered"][k]["base"]
            rate = "无成交" if f["retained"] is None else f"{f['retained']:.1%}"
            lines.append(
                f"|{LABELS[k]}|{f['skipped']}|{f['would_win']}|{fmt(f['would_net'])}|{f['cost_saved']:.4f}|{rate}|"
            )
        lines += [
            "",
            "相对新选币的总拦截见上表。下表仅统计在旧弱市过滤基础上新增的拦截，金额为常规成本下的 USDT。",
            "",
            "|方案|预热后时点|至少一币触发|新增拦截|误拦盈利笔数|错过盈利|避免亏损|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k in policy.EXTRA:
            a = r["gates"][k]
            d = r["filtered"][k]["base"]["incremental"]
            lines.append(
                f"|{LABELS[k]}|{a['warm']}|{a['market_times']}|{a['hit_existing']}|{d['would_win']}|{d['profit_missed']:.5f}|{d['loss_avoided']:.5f}|"
            )
        for k, v in r["paired"]["base"].items():
            lines += [
                "",
                f"主方案相对{LABELS[k]}净增益 {fmt(v['gain'])} USDT，剔除增益最高周后为 {fmt(v['excluding_strongest'])}。",
            ]
    return ("\n".join(lines) + "\n").encode("utf8")


def save():
    p, spec = fit.validated()
    weights = fit.read(ROOT / "replicas.json")
    check(
        weights["model"] == store.digest(fit.OUT / "model.json"), "model not backed up"
    )
    main, extra = ev.evaluate()
    files = [ROOT / "archives.json", ROOT / "replicas.json"]
    for path, _ in fit.archives.inventory(p).values():
        if path.parent == store.safe_path(ROOT / "public"):
            files.extend(
                [
                    path.relative_to(Path.cwd()),
                    fit.archives.arch._sidecar(path).relative_to(Path.cwd()),
                ]
            )
    check(len(files) == 170, "expected manifests plus 84 public source pairs")
    for (result, logs, trace, values), prefix, name in (
        (main, "", "result.json"),
        (extra, "boundary-", "boundary.json"),
    ):
        for kind, items in [("tickets", logs), ("choices", trace)]:
            path = ROOT / (prefix + kind + ".jsonl")
            store.publish_file(path, data=ev.prior.old.old.journal_bytes(items))
            files.append(path)
            result[kind + "_sha"] = store.digest(path)
        output = ROOT / (prefix + "forecasts.npz")
        result["forecast_sha"] = fit.previous.base.export.publish_npz(output, values)
        files.append(output)
        result.update(
            model=weights["model"],
            parent=weights["receipt"],
            plan=store.digest(ROOT / "protocol.json"),
            archive=store.digest(ROOT / "archives.json"),
        )
        path = ROOT / name
        store.publish_file(path, data=store.encode(result))
        check(store.encode(fit.read(path)) == store.encode(result), "result changed")
        files.append(path)
    report = ROOT / "REPORT.md"
    store.publish_file(report, data=render(p, spec, main[0], extra[0]))
    check(fit.validated()[0] == p, "plan drift during replay")
    receipt = fit.extend(
        weights["receipt"], "adapt16-replay", "adapt16-weights", files + [report]
    )
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "result": store.digest(ROOT / "result.json"),
                "boundary": store.digest(ROOT / "boundary.json"),
                "report": store.digest(report),
                "receipt": receipt,
                "verified": True,
                "execution": "none",
                "promotion": False,
                "diagnostic_only": False,
            }
        ),
    )
    print(
        "ledgers verified",
        main[0]["decisions"],
        extra[0]["decisions"],
        "receipt",
        receipt,
        flush=True,
    )
