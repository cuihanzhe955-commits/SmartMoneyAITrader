"""Publish locally verified offline ledgers. No promotion or trading."""

from pathlib import Path

from scripts import spot_conditional_eval as ev
from scripts import spot_conditional_fit as fit
from scripts import spot_model_store as store
from scripts import spot_stress_finish as independent
from scripts import spot_stress_readout as audit
from scripts.spot_model_store import require as check

ROOT = fit.ROOT


def fmt(n):
    return "样本不足" if n is None else f"{n:+.5f}"


def render(p, spec, summary):
    ok = all(a["screen_passed"] for a, b in summary.values())
    labels = {
        "spread": "原混合方案",
        "solo": "原独立预测",
        "choice_blend": "现金模型混合",
        "choice": "现金模型",
        "factor": "市场与单币分解",
        "conditional": "分涨跌情景预测单币强弱",
        "peer": "历史基准",
    }
    lines = [
        "# 分涨跌情景预测单币强弱 · 12 小时现货模拟",
        "",
        "通过本次筛选，仍需独立验证。"
        if ok
        else "未通过盈利验收。详见各组 result.json 的 failed。",
        "",
        "两组各以 400 USDT 模拟，每笔常规 25。单边手续费 0.10%，常规滑点 0.15%，压力滑点 0.30%。风控和风险预留不变，逐分钟估计清仓回撤。按 UTC 入场周剔除各自最佳周且不补仓。交易不足两周不作剔除检验。",
        "新增币种，使用与上一轮相同的 2025-10 至 2026-11，检验跨币种迁移。BTC 与 ETH 仅作背景。月初补充时点独立列出。没有接入账户或提交订单。",
        f"训练 CUDA 更新 {sum(x['steps']['cuda'] for x in spec['members'])} 次，CPU 更新 {sum(x['steps']['cpu'] for x in spec['members'])} 次。",
    ]
    for g, pair in summary.items():
        lines += [
            "",
            f"## {g} 组 · " + "、".join(x for x in p["groups"][g] if x in p["targets"]),
        ]
        for tag, result in zip(("主样本", "月初补充"), pair, strict=True):
            lines += [
                "",
                f"### {tag} · {result['decisions']} 个时点",
                "",
                "|方案|滑点|成交|盈利笔数|费用和滑点|净额 USDT|最大回撤|剔除最佳周净额|",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
            for level, kind in (("base", "常规"), ("stress", "压力")):
                for k, name in labels.items():
                    b = result["books"][k][level]
                    lines.append(
                        f"|{name}|{kind}|{b['tickets']}|{b['wins']}|{b['fee'] + b['slip']:.5f}|{fmt(b['net'])}|{b['drawdown_pct']:.4f}%|{fmt(b['without_best_week'])}|"
                    )
            direction = result["direction"]
            lines += [
                "",
                f"六币均值扣成本为正的实际占比 {direction['positive_fraction']:.2%}，模型平均概率 {direction['predicted_positive']:.2%}，布里尔分数 {direction['brier']:.5f}。概率固定为一半时该分数为 0.25。按估计概率过半判断涨跌，命中 {direction['sign_accuracy']:.2%}，恒判不涨命中 {direction['no_rise_accuracy']:.2%}。",
            ]
            for k in ("choice", "factor", "conditional"):
                s = result["selection"][k]
                a = result["attribution"][k]
                lines += [
                    "",
                    f"{labels[k]}在 {s['universe']} 条候选中有 {s['safe']} 条通过基础风控，{s['after_cost']} 条预期覆盖交易成本，{s['after_reserve']} 条通过风险预留，成交 {s['trades']} 笔。",
                    (
                        f"六币平均收益方向准确率 {a['market_sign_accuracy']:.2%}，恒判不涨 {a['always_cash_sign_accuracy']:.2%}。平均收益预测绝对误差 {a['market_mae_bp']:.2f} 基点，单币相对收益绝对误差 {a['relative_mae_bp']:.2f} 基点。"
                        f"按每笔 25 USDT 折算，市场共同部分贡献 {a['active_market_bp'] * 0.0025:+.5f}，单币相对部分贡献 {a['active_relative_bp'] * 0.0025:+.5f}。"
                    ),
                ]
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
    arms = (*audit.ARMS, "conditional")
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
                and result["primary"] == "conditional"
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
    report = ROOT / "REPORT.md"
    store.publish_file(report, data=render(p, spec, summary))
    check(fit.validated()[0] == p, "plan drift during replay")
    receipt = fit.extend(
        weights["receipt"],
        "cond16-replay",
        "cond16-weights",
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
