"""Reader-facing offline results and verified, append-only receipts."""

from pathlib import Path

from scripts import spot_model_backup as backup
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_swing_eval as ev
from scripts import spot_swing_fit as fit
from scripts import spot_tail_data as d

ROOT = fit.ROOT
check = store.require
NAMES = {
    "old": "原始模型 4h",
    "old_one": "原模型单选 4h",
    "roles_memory": "双模型＋历史记忆 4h",
    "joint": "联合过滤 4h",
    "payoff": "收益排序 4h",
    "roles_memory_12h": "双模型＋记忆延长至 12h",
    "joint_12h": "联合过滤延长至 12h",
    "payoff_12h": "收益排序延长至 12h",
    "swing": "新模型 12h",
}


def fmt(n):
    return "无样本" if n is None else f"{n:.4f}"


def pct(n):
    return "无样本" if n is None else f"{100 * n:.2f}%"


def report(p, r):
    panel = r["panel"]
    m = r["metrics"]
    verdict = r["verdict"]
    diagnosis = d.read(ROOT / "diagnosis.json")
    trial = diagnosis["counterfactual_one_per_time_without_veto"]
    text = ["# 12 小时现货模型复验", ""]
    if panel == "cross":
        text += [
            "**通过本轮离线门槛，未启用交易。**"
            if verdict["passed"]
            else "**未通过盈利验收。保留原模型，不启用新模型。**",
            "",
            "2026 年 1 至 11 月。使用六个新标的，部分市场日期及 BTC、ETH 背景与先前研究重合，只能检验跨币种表现。",
        ]
    else:
        text += [
            "**单日观察，不做盈利验收。** 仅看 2026 年 12 月 14 日 UTC 00、04、08 时的决策。前四天只提供历史输入，不并入跨月总额。"
        ]
    text += [
        "",
        "## 研究问题",
        "",
        f"上一组收益排序模型没有交易。在不执行其风险拦截的事后对照中，每个时点最多取一笔，共 {trial['rows']} 笔，扣成本合计 {fmt(trial['net'])} USDT。这些是假设成交，没有真实下单。",
        "原联合过滤有正毛收益，但不足以支付交易成本。新测试保留旧版 4 小时对照，另设沿用旧信号、直接持有 12 小时的对照。新模型通过过去 72 小时的相对强弱、成交量和买卖流量预测未来 12 小时收益及下探风险。",
        "",
        "## 测试口径",
        "",
        "历史来源为[币安公开分钟归档](https://github.com/binance/binance-public-data)，逐份核对官方校验和。标的为 "
        + "、".join(p["targets"])
        + "。BTC、ETH 只提供市场背景。",
        f"共有 {m['eligible']} 行可选标的。每 4 小时决策，下一分钟收盘价模拟成交。12 小时策略同时最多持有一笔，持仓期间不重复买入。单组初始资金为 400 USDT，常规档每笔含买入成本 25 USDT。除常规档外，压力档固定买入数量。",
        "单边手续费 0.10%，常规单边滑点 0.15%，压力档 0.30%。这些是预设回测成本，未使用账户实际费率或逐档订单簿。最大回撤按每分钟收盘清算估值。剔除最佳周按 UTC 决策周重算原交易的净值路径，不补开其他仓位。未交易不能认定为盈利。",
        "",
        "## 总体对照",
        "",
        "|方案|成本|笔数|净额 USDT|收益 %|最大回撤 %|每笔净额|剔除最佳周净额|剔除后回撤 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in p["arms"] + p["long_arms"] + ["paired", "basket"]:
        for level in ("base", "stress"):
            if a == "paired":
                b = r["same_entry_4h"][level]
                label = "新模型同一批入场持有 4h"
            elif a == "basket":
                b = r["long"]["swing"][level]["basket"]
                label = "同额同刻六币篮子 12h"
            elif a in p["arms"]:
                b = r["short"][a][level]
                label = NAMES[a]
            else:
                b = r["long"][a][level]["book"]
                label = NAMES[a]
            rest = b.get("excluded_best_week") or {}
            text.append(
                "|"
                + "|".join(
                    [
                        label,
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
                            ],
                        ),
                    ]
                )
                + "|"
            )
    b = r["long"]["swing"]["base"]["book"]
    same = r["same_entry_4h"]["base"]
    basket = r["long"]["swing"]["base"]["basket"]
    text.extend(
        [
            "",
            "## 新模型归因",
            "",
            f"- 毛收益 {fmt(b['gross'])} USDT，手续费 {fmt(b['fee'])}，滑点 {fmt(b['slip'])}，净收益 {fmt(b['net'])}。移除最好一笔后为 {fmt(b['without_best_ticket'])}。",
            f"- 扣成本后预期为正 {m['positive_net']} 条，减去风险余量后 {m['positive_margin']} 条，风控通过 {m['safe_margin']} 条。按时点择一后 {m['selected']} 次，剔除与持仓重叠的信号后 {m['traded']} 笔，其中盈利 {b['wins']} 笔。",
        ]
    )
    if b["tickets"]:
        text += [
            f"- 相同入场延长至 12 小时的净额差 {fmt(b['net'] - same['net'])} USDT，与同刻等额六币篮子相比的净额差 {fmt(b['net'] - basket['net'])} USDT。",
            f"- 实际选中交易平均预测涨幅 {fmt(m['chosen_forecast_bp'])} 基点，实际涨幅 {fmt(m['chosen_real_bp'])} 基点。期间下探至少 3% 的交易有 {m['chosen_deep']} 笔。",
        ]
    else:
        text += ["- 本组全程空仓，无成交可验证持有期和选择优势。"]
    text.extend(
        [
            "",
            "## 预测质量",
            "",
            f"- 12 小时涨幅平均绝对误差 {fmt(m['mae'])} 基点，固定预测零涨幅为 {fmt(m['flat_mae'])} 基点。平均偏差 {fmt(m['bias'])} 基点。",
            f"- 方向准确率 {pct(m['direction'])}，训练集多数方向对照 {pct(m['prior_direction'])}。市场环境准确率 {pct(m['market']['accuracy'])}，训练集多数环境对照 {pct(m['market']['prior_accuracy'])}。",
            f"- 下探至少 3% 的样本中识别 {m['risk']['caught']}/{m['risk']['events']}，误报 {m['risk']['false_alarms']} 次。风险概率 Brier 分数 {fmt(m['risk']['brier'])}，训练期常数对照 {fmt(m['constant']['brier'])}。风险预警阈值固定在 25%。",
            "",
            "## 分期对照（常规成本，USDT）",
            "",
            "|期间|双模型＋历史记忆 4h|联合过滤 4h|延长联合过滤 12h|新模型 12h|新模型笔数|新模型最大回撤 %|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for unit, row in r["monthly"].items():
        book = row["long"]["swing"]["base"]["book"]
        text.append(
            "|"
            + "|".join(
                [
                    unit,
                    fmt(
                        row["short"]["roles_memory"]["books"]["signal"]["base"]["net"]
                        or 0.0
                    ),
                    fmt(row["short"]["joint"]["books"]["signal"]["base"]["net"] or 0.0),
                    fmt(row["long"]["joint_12h"]["base"]["book"]["net"]),
                    fmt(book["net"]),
                    str(book["tickets"]),
                    fmt(book["drawdown_pct"]),
                ]
            )
            + "|"
        )
    text += [
        "",
        "## 证据和边界",
        "",
        "用重读的 ZIP 收盘价复算时间、逐笔净额、费用、净值和回撤。每期首、中、末时点截除未来行情，复算特征与预测。训练、挑选轮次、偏差校准及验证按时间分开，检查标签未跨期。12 小时预测每 4 小时观察一次，观察样本并不独立。所有结果限离线研究。",
        f"未通过的检查共 {len(verdict['failures'])} 项，完整门槛及逐项结果见 protocol.json 和本组 result.json。short.jsonl 含 4 小时逐笔明细，long.jsonl 按常规和压力分列，不能合并当成交数。",
        "",
    ]
    return "\n".join(text).encode("utf-8")


def verify(panel):
    p, r, files = ev.recheck(panel)
    out = ROOT / panel
    store.publish_file(out / "REPORT.md", data=report(p, r))
    summary = {
        "panel": panel,
        "reconciled": True,
        "result": store.digest(out / "result.json"),
        "passed": r["verdict"]["passed"],
        "promotion": False,
        "live": False,
        "execution": "none",
        "report": store.digest(out / "REPORT.md"),
    }
    store.publish_file(out / "verified.json", data=store.encode(summary))
    stage = "swing15-" + panel
    paths = [
        out / k
        for k in (
            "before.json",
            "forecasts.npz",
            "result.json",
            "short.jsonl",
            "long.jsonl",
            "verified.json",
            "REPORT.md",
        )
    ]
    paths.append(ROOT / ("archives-" + panel + ".json"))
    if panel == "cross":
        paths.extend((ROOT / "replicas.json", ROOT / "test-proof.json"))
        previous = d.read(ROOT / "replicas.json")["receipt"]
        family = "swing15-weights"
    else:
        paths.append(ROOT / "cross" / "receipt.json")
        previous = d.read(ROOT / "cross" / "receipt.json")["receipt"]
        family = "swing15-cross"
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
        and len([z for z in paths if z.suffix == ".zip"])
        == (66 if panel == "cross" else 40),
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
    store.publish_file(out / "receipt.json", data=store.encode(info))
    print("readback and two replicas OK", panel, info, flush=True)
    if panel == "recent":
        cross = d.read(ROOT / "cross" / "verified.json")
        check(
            cross["reconciled"]
            and cross["result"] == store.digest(ROOT / "cross" / "result.json")
            and cross["report"] == store.digest(ROOT / "cross" / "REPORT.md"),
            "cross panel changed",
        )
        store.publish_file(
            ROOT / "REPORT.md",
            data=(ROOT / "cross" / "REPORT.md").read_bytes()
            + b"\n---\n\n"
            + (out / "REPORT.md").read_bytes(),
        )
        store.publish_file(
            ROOT / "research-receipt.json",
            data=store.encode(
                {
                    **info,
                    "profit_gate": cross["passed"],
                    "report": store.digest(ROOT / "REPORT.md"),
                    "cross": cross,
                    "recent": summary,
                }
            ),
        )
