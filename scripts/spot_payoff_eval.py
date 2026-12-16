"""Blind, offline, immutable comparison of the payoff candidate and frozen controls."""

import json

import numpy as np

from scripts import spot_edge_eval as score
from scripts import spot_model_backup as backup
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_payoff_archives as archives
from scripts import spot_payoff_fit as fit
from scripts import spot_payoff_ledger as ledger
from scripts import spot_payoff_model as model
from scripts import spot_severity_assess as assess
from scripts import spot_severity_control as control
from scripts import spot_severity_data as dataset
from scripts import spot_severity_eval as previous
from scripts import spot_tail_data as d

ROOT = fit.ROOT
FAMILY = "payoff15-validation"
check = store.require


def predictions(v, fresh):
    check(
        not (
            {"truth", "drop", "timestamp", "observed_adverse", "environment"} & set(v)
        ),
        "premature label",
    )
    v.update({"payoff_" + k: val for k, val in fresh.items()})
    v["payoff_flag"], v["payoff_net"], v["payoff_margin"] = model.select(
        v["eligible"],
        fresh["pred"],
        np.maximum(fresh["loss"], v["tail_loss"]),
        np.maximum(fresh["excess"], v["tail_excess"]),
        np.maximum(fresh["extreme"], v["fresh_extreme"]),
        v["tail_extreme"],
        v["role_mixed"],
        v["role_unfamiliar"],
    )
    return v


def forecast(torch, state, bars, tape, idx, start):
    base, nets, norm, cal = state
    v = previous.forecast(torch, base, bars, tape, idx, start)
    x, s = dataset.features(bars, tape, idx, norm)
    check(np.array_equal(s, v["vol_scale"]), "feature scale mismatch")
    raw = fit.forecast(torch, nets, x, s)
    return predictions(v, fit.base.m.adjust(raw, s, cal))


def month_batch(torch, state, p, month, files):
    bars, tape = archives.read(p, files, month)
    origin = d.arch.rd.start(month)
    idx = np.arange(1679, len(bars) - 241, 240)
    check(
        len(idx) > 0 and np.array_equal(idx, dataset.eligible_grid(bars, tape, False)),
        "incomplete grid",
    )
    stamps = origin + (idx + 1) * 60000
    v = forecast(torch, state, bars, tape, idx, origin)
    # Re-score the first, middle and last decision with all later prices removed.
    prefix = []
    for j in (0, len(idx) // 2, len(idx) - 1):
        stop = idx[j] + 1
        truncated = forecast(
            torch, state, bars[:stop], tape[:stop], idx[j : j + 1], origin
        )
        compared = control._compare(
            truncated,
            {k: row[j * 8 : j * 8 + 8] for k, row in v.items()},
            month + " past-only",
        )
        prefix.append(
            {"stamp": int(stamps[j]), "max_abs_error": max(compared.values())}
        )
    truth, draw, drop, env = dataset.labeled(bars, idx)
    paths = bars[idx[:, None] + np.arange(1, 242)]
    check(
        np.allclose(
            (paths[:, -1] / paths[:, 0] - 1).ravel() * 1e4, truth, atol=1e-8, rtol=0
        ),
        "entry clock drift",
    )
    v.update(
        timestamp=stamps.repeat(8),
        truth=truth,
        drop=drop,
        observed_adverse=draw,
        environment=env,
    )
    return (stamps, paths, v, tuple(p["arms"])), {
        "grid": len(idx),
        "eligible": int(v["eligible"].sum()),
        "coverage": 1.0,
        "first": int(stamps[0]),
        "last": int(stamps[-1]),
        "prefix": prefix,
    }


def decision(monthly, total, coverage, risks, attribution):
    def remap(row):
        return {("edge" if k == "payoff" else k): row[k] for k in sorted(row)}

    verdict = score.assess(
        {m: remap(row) for m, row in monthly.items()}, remap(total), coverage
    )
    failures = verdict["failures"]
    if (
        total["payoff"]["estimates"]["all"]["mae"]
        >= total["old"]["estimates"]["all"]["mae"]
    ):
        failures.append("signed_mae")
    for level, row in attribution["payoff"].items():
        if (row["without_best_ticket"] or 0) <= 0:
            failures.append(level + ":without_best_ticket")
    if (
        risks["payoff"]["recall"] is None
        or risks["payoff"]["caught"] < risks["tail"]["caught"]
    ):
        failures.append("extreme_recall")
    if risks["payoff"]["brier"] > risks["tail"]["brier"]:
        failures.append("extreme_brier")
    failures.sort()
    verdict["passed"] = not failures
    return verdict


def describe(p, prior, v, total, monthly, coverage, journal):
    eligible = v["eligible"]
    adverse = v["observed_adverse"][eligible] >= 300 - 1e-9
    risks = {
        name: assess.tail_stats(v[name + "_extreme"][eligible], adverse)
        for name in ("tail", "fresh", "payoff")
    }
    risks["market"] = assess.market(v, prior)
    attribution = {a: previous.parent.attribution(journal, a) for a in p["arms"]}
    verdict = decision(monthly, total, coverage, risks, attribution)
    return {"attribution": attribution, "risks": risks, "verdict": verdict}


def evaluate():
    import torch

    p, spec = fit.validated()
    _, parent = fit.prior.validated()
    check(
        score.books.CAPITAL == 400
        and score.books.TICKET == 25
        and score.books.FEE == 0.001
        and score.LEVELS == {"base": 0.0015, "stress": 0.003},
        "cost mismatch",
    )
    files = archives.inventory(p)
    nets = [
        model.load(
            torch, fit.base.parent.read_weights(fit.OUT / r["file"], r["sha256"])
        )
        for r in spec["members"]
    ]
    state = (
        previous.build(torch, parent),
        nets,
        spec["data"]["norm"],
        spec["calibration"],
    )
    evidence = {
        "protocol": fit.LOCK,
        "seal": store.digest(ROOT / "sealed.json"),
        "model": store.digest(fit.OUT / "model.json"),
        "archives": store.digest(ROOT / "archives.json"),
    }
    store.publish_file(ROOT / "before.json", data=store.encode(evidence))
    monthly, coverage, batches = {}, {}, []
    for m in p["months"]:
        d.arch.ds.yield_for_desk()
        batch, c = month_batch(torch, state, p, m, files)
        coverage[m] = c
        batches.append(batch)
        monthly[m] = score.analyze(batch, p["assets"])
        print("priced", m, c["grid"], flush=True)
    whole = score.ev.pool(batches)
    v = whole[2]
    total = score.analyze(whole, p["assets"])
    score.fe.reconcile(monthly, total, p["arms"])
    journal = [r for a in p["arms"] for r in score.tickets(whole, p["assets"], a)]
    audit = previous.verify.verify_tickets({"total": total}, v, journal, p)
    independent = ledger.reconcile(p, files, v, total)
    weekly = previous.verify_weeks(journal, independent["books"])
    result = describe(
        p, parent["calibration"]["market_prior"], v, total, monthly, coverage, journal
    )
    tickets = b"".join(store.encode(row) + b"\n" for row in journal)
    result.update(
        before=store.digest(ROOT / "before.json"),
        tickets=store.sha(tickets),
        total=total,
        monthly=monthly,
        coverage=coverage,
        eligible=int(v["eligible"].sum()),
        independent=independent,
        ticket_totals=audit,
        weeks=weekly,
        execution="none",
        promotion=False,
    )
    store.encode(result)
    store.publish_file(ROOT / "tickets.jsonl", data=tickets)
    result["predictions"] = fit.base.export.publish_npz(ROOT / "forecasts.npz", v)
    store.publish_file(ROOT / "result.json", data=store.encode(result))
    print("tickets", len(journal), "gate", result["verdict"]["passed"], flush=True)


def fmt(x):
    return "无样本" if x is None else f"{x:.4f}"


def report(p, r):
    labels = {
        "old": "原模型",
        "old_one": "原模型单选",
        "roles_memory": "双模型＋历史记忆",
        "joint": "上轮联合过滤",
        "payoff": "本轮收益排序",
    }
    gate = r["verdict"]
    text = [
        "# 现货收益排序模型 · 独立币种复验",
        "",
        "通过本轮研究门槛，仍不自动启用。"
        if gate["passed"]
        else "未通过本轮研究门槛，保留全部对照，不自动启用。",
        "",
        f"2026 年 1–11 月，共 {r['eligible']} 个可选币种时点。测试标的是 {', '.join(p['targets'])}。BTC、ETH 只提供市场背景。原币组也使用过这些月份，本次验证的是跨币种泛化，不能证明未来盈利。",
        "",
        "采用币安公开现货分钟历史数据，每月独立预热，每四小时决策，下一分钟收盘价模拟成交，持有 240 分钟。初始 400 USDT，每笔 25 USDT。单边手续费 0.10%，单边滑点 0.15%，压力档 0.30%。成本为预设情景，未使用账户实际费率或盘口成交。",
        "",
        "## 扣成本后结果",
        "",
        "|方案|成本|笔数|净额 USDT|收益 %|最大回撤 %|每笔净额|剔除最佳周后净额|剔除后回撤 %|同刻等额篮子净额|随机对照净额|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in p["arms"]:
        for level in ("base", "stress"):
            b = r["independent"]["books"][a][level]
            controls = r["total"][a]["books"]
            rest = b["excluded_best_week"] or {}
            text.append(
                "|"
                + "|".join(
                    [
                        labels[a],
                        "常规" if level == "base" else "压力",
                        str(b["tickets"]),
                        *map(
                            fmt,
                            [
                                b["net"],
                                b["return_pct"],
                                b["drawdown_pct"],
                                b["mean"],
                                b["without_best_week"],
                                rest.get("drawdown_pct"),
                                controls["basket"][level]["net"],
                                controls["shuffle"][level]["net"],
                            ],
                        ),
                    ]
                )
                + "|"
            )
    text.extend(
        [
            "",
            "## 预测与风险",
            "",
            "|方案|全部时点 MAE（基点）|原信号上偏差|入选平均预测|入选实际涨幅|入选预测偏差|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a in p["arms"]:
        q = r["total"][a]["estimates"]
        text.append(
            "|"
            + labels[a]
            + "|"
            + "|".join(
                map(
                    fmt,
                    [
                        q["all"]["mae"],
                        q["common"].get("bias"),
                        *[
                            q["chosen"].get(k)
                            for k in ("predicted", "realized", "bias")
                        ],
                    ],
                )
            )
            + "|"
        )
    text.extend(["", "下列极端风险指持仓期相对入场价下探至少 3%，预警阈值为 25%。"])
    for k, desc in [
        ("tail", "原尾部风险"),
        ("fresh", "上轮联合模型"),
        ("payoff", "本轮收益排序"),
    ]:
        row = r["risks"][k]
        text.append(
            f"- {desc} 识别 {row['caught']}/{row['events']}，误报 {row['false_alarms']}，Brier {fmt(row['brier'])}。"
        )
    market = r["risks"]["market"]
    text.extend(
        [
            "",
            f"市场环境沿用冻结模型，准确率 {fmt(market['accuracy'])}，固定多数类对照 {fmt(market['prior_accuracy'])}。该指标只作诊断。",
            "",
            "## 逐月常规净额（USDT）",
            "",
            "|月份|" + "|".join(labels[a] for a in p["arms"]) + "|",
            "|---|" + "---:|" * len(p["arms"]),
        ]
    )
    for m in p["months"]:
        text.append(
            "|"
            + m
            + "|"
            + "|".join(
                fmt(r["monthly"][m][a]["books"]["signal"]["base"]["net"])
                for a in p["arms"]
            )
            + "|"
        )
    text.extend(
        [
            "",
            "## 验收依据",
            "",
            "剔除最佳周按 UTC 自然周重算资金曲线。完整的基准比较、拦截与新增交易、成本归因、失败条件和逐月覆盖见 result.json。逐笔记录见 tickets.jsonl。零笔不视为盈利。",
            "",
            "未通过的检查共 " + str(len(gate["failures"])) + " 项。",
            "",
        ]
    )
    return "\n".join(text).encode("utf-8")


def verify():
    p, _ = fit.validated()
    _, parent = fit.prior.validated()
    files = archives.inventory(p)
    r = d.read(ROOT / "result.json")
    before = d.read(ROOT / "before.json")
    check(
        before
        == {
            "protocol": fit.LOCK,
            "seal": store.digest(ROOT / "sealed.json"),
            "model": store.digest(fit.OUT / "model.json"),
            "archives": store.digest(ROOT / "archives.json"),
        }
        and r["before"] == store.digest(ROOT / "before.json")
        and r["tickets"] == store.digest(ROOT / "tickets.jsonl")
        and r["predictions"] == store.digest(ROOT / "forecasts.npz")
        and sorted(r["monthly"]) == p["months"] == sorted(r["coverage"])
        and r["execution"] == "none"
        and r["promotion"] is False,
        "score receipt differs",
    )
    with np.load(ROOT / "forecasts.npz", allow_pickle=False) as rows:
        v = {k: rows[k] for k in rows}
    journal = [
        json.loads(line) for line in (ROOT / "tickets.jsonl").read_bytes().splitlines()
    ]
    audit = previous.verify.verify_tickets(r, v, journal, p)
    score.fe.reconcile(r["monthly"], r["total"], p["arms"])
    independent = ledger.reconcile(p, files, v, r["total"])
    weeks = previous.verify_weeks(journal, independent["books"])
    summary = describe(
        p,
        parent["calibration"]["market_prior"],
        v,
        r["total"],
        r["monthly"],
        r["coverage"],
        journal,
    )
    for key, value in dict(
        **summary, weeks=weeks, independent=independent, ticket_totals=audit
    ).items():
        check(store.encode(value) == store.encode(r[key]), "readback mismatch " + key)
    store.publish_file(ROOT / "REPORT.md", data=report(p, r))
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "reconciled": True,
                "sha256": store.digest(ROOT / "result.json"),
                "passed": r["verdict"]["passed"],
                "promotion": False,
                "live": False,
                "execution": "none",
                "report": store.digest(ROOT / "REPORT.md"),
            }
        ),
    )
    paths = [
        ROOT / k
        for k in (
            "before.json",
            "archives.json",
            "replicas.json",
            "result.json",
            "tickets.jsonl",
            "forecasts.npz",
            "verified.json",
            "REPORT.md",
            "test-proof.json",
        )
    ]
    paths.extend(
        f
        for f in (ROOT / "public").iterdir()
        if f.is_file() and f.name.endswith((".zip", ".CHECKSUM"))
    )
    check(
        len(set(paths)) == len(paths)
        and len([a for a in paths if a.suffix == ".zip"]) == 66,
        "incomplete target files",
    )
    previous_release = d.read(ROOT / "replicas.json")["receipt"]
    dest = ROOT / "research-receipt.json"
    name = fit.inputs_parent(
        previous_release, FAMILY, "payoff15-weights", sorted(paths)
    )
    a, b = backup.open_pair()
    book = release.checked_release(a, name)
    check(
        book == release.checked_release(b, name) and a.root.drive != b.root.drive,
        "release mismatch",
    )
    version = book[FAMILY]["version"]
    check(
        a.verify(version) == b.verify(version)
        and set(a.manifest(version)["files"]) == {f.as_posix() for f in paths},
        "missing backup",
    )
    info = {
        "receipt": name,
        "previous": previous_release,
        "family": FAMILY,
        "version": version,
        "verified": True,
        "drives": [a.root.drive, b.root.drive],
        "new_files": len(paths),
        "execution": "none",
        "profit_gate": r["verdict"]["passed"],
        "promoted": False,
        "report": store.digest(ROOT / "REPORT.md"),
    }
    store.publish_file(dest, data=store.encode(info))
    print(info, flush=True)
