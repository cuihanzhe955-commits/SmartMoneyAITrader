"""Offline-only paired review. This adds no order path and does not promote a model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import spot_clock_router as router
from scripts import spot_model_store as store

ROOT = Path("artifacts/dec16-clock-router-v1")
check = store.require


def read(path):
    return json.loads(store.safe_path(path).read_bytes())


def fmt(x):
    return "样本不足" if x is None else f"{x:.5f}"


def render(r):
    out = [
        "# 模型对照与历史择模",
        "",
        (
            "同一组 6 个新币种，2025 年 10 月至 2026 年 11 月。日期与之前研究重叠。"
            "独立日样本不合并，仅在所属任务的 DAY.md 查看。费用为假设，未接交易接口。"
        ),
        "",
        (
            "初始 400 USDT，每笔 25 USDT，每边手续费 0.10%，每边滑点常规 0.15%、压力 0.30%。"
            "回撤按逐分钟可退出净值计算。最佳周按各自成交的 UTC 决策时间划分，删除后不补交易。"
        ),
        "",
        "|模型|成本|成交|毛额|手续费|滑点|净额 USDT|净收益 %|最大回撤 %|剔除最佳周净额|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"peer": "原模型", "tide": "新模型", "router": "历史择模"}
    for level in ("base", "stress"):
        for name, title in labels.items():
            b = r["books"][name][level]
            cost = "常规" if level == "base" else "压力"
            cells = [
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
            out.append(f"|{title}|{cost}|{b['tickets']}|" + "|".join(cells) + "|")
    out += [
        "",
        "## 用同一周核对优势",
        "",
        "剔除候选最赚钱的一周时，同时从原模型剔除该周。样本不足两个成交周时不作结论。",
    ]
    for name in ("tide", "router"):
        m = r["matched"][name]["base"]
        if m is not None:
            out.append(
                f"- {labels[name]}剔除 {m['week']} 后净额 {fmt(m['candidate'])}，"
                f"原模型同期 {fmt(m['peer'])}，差额 {fmt(m['gain'])} USDT。"
            )
        else:
            out.append(f"- {labels[name]}样本不足。")
    out += [
        "",
        "## 选择规则与空仓归因",
        "",
        (
            f"共 {r['timestamps']} 个决策时点。历史充足 {r['history_ok']} 个，其中选用新模型 {r['selection_count']} 次。"
            "仅用近 28 天已走完 721 分钟的 04、16 UTC 样本，至少 14 个时点。市场方向、收益能否覆盖成本、"
            "涨幅绝对误差三项中严格胜出至少两项才切换。两者共用一条持仓时间线和原风控。"
        ),
        "",
        "|模型|预测未涨|不覆盖成本|余量不足|风险否决|合格候选|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, title in labels.items():
        cells = [
            str(r["veto"][name][k]["n"])
            for k in ("direction", "cost", "reserve", "risk", "admitted")
        ]
        out.append("|" + title + "|" + "|".join(cells) + "|")
    out.extend(
        [
            "",
            (
                "这里的候选按行计数，可能同一时点出现多条。各类事后净收益基点只作诊断，不加总为账户利润。"
                "历史择模是事前固定的附加实验，不能替代原先冻结的主验收。未接模拟或实盘账户，未自动替换模型。"
            ),
            "",
        ]
    )
    return "\n".join(out).encode("utf8")


def assess(which):
    if which == "original":
        from scripts import spot_tide_supplement as study
    elif which == "paced":
        from artifacts.dec16_paced_v1 import supplement as study
    else:
        raise ValueError("unknown study")
    protocol = read(ROOT / "protocol.json")
    from scripts.spot_clock_job import verify

    verify(protocol)
    p, _, receipt = study.context()
    check(
        not any(p["permissions"].values())
        and receipt["execution"] == "none"
        and receipt["promoted"] is False,
        "non-research input",
    )
    root = study.ROOT
    ev = study.ev
    r = read(root / "result.json")
    files = ev.archives.inventory(p)
    with np.load(root / "forecasts.npz", allow_pickle=False) as z:
        v = {k: z[k] for k in z}
    chunks = ev.reconstruct(p, "cross", files, v, r["baseline"]["monthly"])
    t = np.concatenate([q[0] for q in chunks.values()])
    paths = np.concatenate([q[1] for q in chunks.values()])
    a, trace, journal = router.compare(t, paths, v, r["challengers"])
    a.update(
        study=which,
        parent=receipt["receipt"],
        scope="secondary paired diagnostic",
        primary_pass=r["verdict"]["passed"],
        market=r["market"],
        protocol=store.digest(ROOT / "protocol.json"),
        execution="none",
        promotion=False,
    )
    for name, items in (("choices", trace), ("tickets", journal)):
        data = ev.old.journal_bytes(items)
        store.publish_file(ROOT / (name + ".jsonl"), data=data)
        a[name + "_sha"] = store.sha(data)
    verify(protocol)
    store.publish_file(ROOT / "result.json", data=store.encode(a))
    store.publish_file(ROOT / "REPORT.md", data=render(a))
    check(
        store.encode(a) == store.encode(read(ROOT / "result.json")), "readback mismatch"
    )
    listing = [
        ROOT / p
        for p in (
            "protocol.json",
            "result.json",
            "choices.jsonl",
            "tickets.jsonl",
            "REPORT.md",
            "test-proof.json",
        )
    ]
    listing.extend(Path(k) for k in protocol["source"])
    files_to_copy = {}
    for path in listing:
        study.fit.base.parent.bk.put(files_to_copy, path)
    saved = study.fit.release.extend(
        receipt["receipt"],
        "clock16-review",
        files_to_copy,
        receipt["family"],
        protocol=a["protocol"],
    )
    check(
        saved and r["forecasts"] == store.digest(root / "forecasts.npz"),
        "review binding changed",
    )
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "parent": a["parent"],
                "receipt": saved,
                "result": store.digest(ROOT / "result.json"),
                "report": store.digest(ROOT / "REPORT.md"),
                "execution": "none",
                "promotion": False,
            }
        ),
    )
    print("paired review verified", which, len(t), len(trace), flush=True)
