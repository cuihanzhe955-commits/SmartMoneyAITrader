"""Publish full new-panel results only after independent minute-close and trade audit."""

from pathlib import Path

from scripts import spot_focuscheck_eval as ev
from scripts import spot_focusnet_fit as fit
from scripts import spot_model_store as store
from scripts import spot_stress_finish as independent
from scripts import spot_stress_readout as audit
from scripts.spot_model_store import require as check

ROOT = fit.ROOT

LABELS = {
    "spread": "原混合",
    "choice": "现金模型",
    "factor": "拆分",
    "conditional": "区分涨跌",
    "residual_guard": "区分涨跌＋纠偏",
    "focusnet": "高分预测加权训练",
}


def fmt(n):
    return "样本不足" if n is None else f"{n:+.4f}"


def render(p, spec, summary):
    devices = audit.device_counts(
        spec["members"], epochs=p["epochs"], stride=p["save_every"]
    )
    passed = all(a["screen_passed"] for a, b in summary.values())
    lines = [
        "# 高分预测加权训练 · 六方案对照",
        "",
        "满足本次历史筛选，仍需新日期检验。"
        if passed
        else "未通过历史盈利筛选，具体未达标项见各组 result.json 中的 failed。",
        "",
        f"优化更新共 {sum(devices.values())} 步，GPU {devices['cuda']} 步，CPU {devices['cpu']} 步。每组每模型资金 400 USDT，每笔 25 USDT，12 小时持仓。单边手续费 0.10%，常规滑点 0.15%，双倍滑点 0.30%。按每分钟可卖出净值计算最大回撤，净收益单位为 USDT。",
        "",
        "新标的仍使用 2025-10 至 2026-11。仅检验跨币转移。BTC 和 ETH 仅为特征背景。只取公开历史归档完整的币种，存在样本可得性偏差。压力档固定交易时间、资产和数量，不在删周后补单。剔除按 UTC 入场周计算。没有接入真实账户，也不会自动替换原有模型。",
    ]
    for group, pair in summary.items():
        assets = "、".join(
            s.removesuffix("USDT") for s in p["groups"][group] if s in p["targets"]
        )
        for kind, r in zip(("主样本", "月初补充"), pair, strict=True):
            lines.extend(
                [
                    "",
                    f"## {group} 组 · {assets} · {kind} {r['decisions']} 个时点",
                    "",
                    "|方案|笔数|胜|毛收益|成本|净收益|回撤|去最佳周|双滑点|双滑点回撤|双滑点去原最佳周|双滑点重排后去最佳周|",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for k, name in LABELS.items():
                b = r["books"][k]
                a, s, x = b["base"], b["stress"], b["exclusions"]
                lines.append(
                    f"|{name}|{a['tickets']}|{a['wins']}|{fmt(a['gross'])}|{a['fee'] + a['slip']:.4f}|{fmt(a['net'])}|{a['drawdown_pct']:.4f}%|{fmt(x['base_ex'])}|{fmt(s['net'])}|{s['drawdown_pct']:.4f}%|{fmt(x['same_week_ex'])}|{fmt(x['stress_ex'])}|"
                )
            for level, title in (("base", "常规"), ("stress", "双滑点")):
                c = r["guard_excluded"][level]
                lines.extend(
                    [
                        "",
                        f"纠偏对照在{title}下拦截 {c['blocked']} 笔，其中盈利 {c['blocked_winners']} 笔。避免亏损 {c['avoided_loss']:.4f}，错过盈利 {c['missed_profit']:.4f}。",
                    ]
                )
            lines.extend(
                [
                    "",
                    "同币同一时点比较。下表以基点计，100 基点等于 1 个百分点。偏差为预测减实际，平均高估为每笔正误差之和除以全部样本数。",
                    "",
                    "|固定样本|模型|数量|预期毛收益|实际毛收益|偏差|平均绝对误差|平均高估|",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for pop, title in (
                ("common_safe", "共同风控通过"),
                ("old_entries", "区分涨跌的入场"),
                ("new_entries", "加权模型的入场"),
                ("own_entries", "各自成交"),
            ):
                for k, name in LABELS.items():
                    b = r["matched_error"][pop][k]
                    data = "|".join(
                        fmt(b[x])
                        for x in (
                            "expected_bp",
                            "observed_bp",
                            "signed_bp",
                            "absolute_bp",
                            "overshoot_bp",
                        )
                    )
                    lines.append(f"|{title}|{name}|{b['count']}|{data}|")
    return ("\n".join(lines) + "\n").encode("utf8")


def save():
    p, spec = fit.validated()
    weights = fit.read(ROOT / "replicas.json")
    check(
        weights["model"] == store.digest(fit.OUT / "model.json"), "unreplicated model"
    )
    inventory = fit.archives.inventory(p)
    corrections = {a.name: (b, h) for a, _, b, h in inventory.values() if a != b}
    prices = independent.market_reader(ROOT, p, corrections)
    arms = ev.ARMS
    comparisons = {}
    check(p["costs"] == audit.COSTS, "incompatible audit costs")
    files = [ROOT / "archives.json", ROOT / "replicas.json"]
    for raw, _r, up, _h in inventory.values():
        if raw.parent == store.safe_path(ROOT / "public"):
            files += [
                raw.relative_to(Path.cwd()),
                fit.archives.arch._sidecar(raw).relative_to(Path.cwd()),
            ]
            if raw != up:
                files.append(up.relative_to(Path.cwd()))
    for row in fit.read(ROOT / "archives.json")["files"]:
        if "echo" in row:
            day = ROOT / "daily-proof" / row["echo"]["daily"]["url"].split("/")[-1]
            files += [day, fit.archives.arch._sidecar(day).relative_to(Path.cwd())]
    check(
        len(files) == 338 + 3 * sum(row[0] != row[2] for row in inventory.values()),
        "archive count",
    )
    summary = {}
    receipts = {}
    for group, (main, extra) in ev.evaluate(p, spec, inventory):
        print("verified decisions and books", group, flush=True)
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
                    path, data=ev.cash.old.previous.prior.old.old.journal_bytes(items)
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
            check(
                result["assets"] == p["groups"][group]
                and result["primary"] == ev.PRIMARY
                and result["decisions"] == (2248 if kind == "result" else 208),
                "unexpected holdout",
            )
            comparisons[group + "-" + kind] = independent.review(
                ROOT, prices, group, kind, result, arms
            )
            receipts[group][kind] = store.digest(path)
            files.append(path)
    check(set(summary) == {"A", "B"}, "both groups required")
    comparison = ROOT / "comparison.json"
    store.publish_file(comparison, data=store.encode(comparisons))
    files.append(comparison)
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
    check_plan = fit.read(ROOT / "review-plan.json")
    files.extend([ROOT / "review-plan.json", ROOT / "review-proof.json"])
    files.extend(Path(name) for name in check_plan["code"])
    for name, h in check_plan["code"].items():
        check(store.digest(Path(name)) == h, "runtime evaluation drift")
    report = ROOT / "REPORT.md"
    store.publish_file(report, data=render(p, spec, summary))
    check(fit.validated()[0] == p, "plan drift during replay")
    receipt = fit.extend(
        weights["receipt"],
        "focus16-replay",
        "focus16-weights",
        files + [report],
    )
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "result": store.digest(ROOT / "result.json"),
                "boundary": store.digest(ROOT / "boundary.json"),
                "report": store.digest(report),
                "comparison": store.digest(comparison),
                "review_plan": store.digest(ROOT / "review-plan.json"),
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
