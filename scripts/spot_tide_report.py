"""Write a Chinese comparison only after exact offline re-read, then replicate."""

from pathlib import Path

from scripts import spot_model_backup as backup
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_swing_report as old
from scripts import spot_tail_data as d
from scripts import spot_tide_eval as ev
from scripts import spot_tide_fit as fit

ROOT = fit.ROOT
check = store.require
fmt = old.fmt


def report(p, r):
    check(
        r["execution"] == "none"
        and not r["promotion"]
        and not any(p["permissions"].values()),
        "unexpected permissions",
    )
    old_arm = r["challengers"]["peer"]
    current = r["challengers"]["tide"]
    arms = r["challengers"]
    m = r["market"]
    b = current["books"]["base"]["book"]
    verdict = r["verdict"]
    status = (
        "跨标的复验达到本轮门槛，仍需独立日期检验"
        if verdict["passed"]
        else "盈利验收未通过"
    )
    rows = [
        "# 12 小时现货研究 · 市场方向与扣费收益",
        "",
        f"**{status}**。本次模拟 {b['tickets']} 笔，净额 {fmt(b['net'])} USDT，最大回撤 {fmt(b['drawdown_pct'])}%。剔除最佳周后为 {fmt(b['without_best_week'])} USDT。未切换模型，未发送订单。",
        "",
        "## 复验口径",
        "",
        f"盲测标的为 {'、'.join(p['targets'])}，BTC 和 ETH 只作市场背景。2025 年 10 月至 2026 年 11 月共 14 个自然月。更换了币种，早先实验用过相同日期，不能作为独立前向验证。12 月 15 日另见 DAY.md，单日结果不计入本表。",
        "数据为[币安公开历史档案](https://github.com/binance/binance-public-data)。逐份检查官方校验和及分钟连续性，按时间前缀检查信号。每月预热后每 4 小时观察一次，下一分钟收盘价模拟入场，同时限一仓。12 小时方案用满 721 分钟的价格路径，4 小时对照保持原有规则。",
        "初始 400 USDT，每笔基础预算 25 USDT。双边手续费各 0.10%，滑点各 0.15%，压力档滑点各 0.30%，数量保持不变。按每分钟可平仓净值计回撤。剔除最佳周按 UTC 决策时间的 ISO 年周，去除对应成交后重算，不补交易。",
        "手续费和滑点是回测假设。未模拟排队、深度与订单精度。六币等额指数只用于检验择时，拆分后能否实际成交未验证。",
        "",
        "## 账本",
        "",
        "|方案|成本|笔数|净额 USDT|净收益 %|最大回撤 %|去掉最佳周净额|去掉后回撤 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    baseline = r["baseline"]
    controls = [
        ("原始 4h", baseline["short"]["old"]),
        ("双模型＋记忆 4h", baseline["short"]["roles_memory"]),
        ("联合过滤 4h", baseline["short"]["joint"]),
        ("原 12h", {k: w["book"] for k, w in baseline["long"]["swing"].items()}),
    ]
    for key, caption in (
        ("static", "固定版"),
        ("adaptive", "延迟纠偏"),
        ("peer", "上轮选币"),
        ("direction", "方向模型按余量选币"),
        ("tide", "新方向模型＋原选币"),
    ):
        controls.append(
            (caption, {k: x["book"] for k, x in arms[key]["books"].items()})
        )
    controls.append(
        ("新方案同刻等额六币", {k: x["basket"] for k, x in current["books"].items()})
    )
    for label, books in controls:
        for level, title in (("base", "常规"), ("stress", "压力")):
            a = books[level]
            after = (a.get("excluded_best_week") or {}).get("drawdown_pct")
            rows.append(
                f"|{label}|{title}|{a['tickets']}|{fmt(a['net'])}|{fmt(a['return_pct'])}|{fmt(a['drawdown_pct'])}|{fmt(a['without_best_week'])}|{fmt(after)}|"
            )
    rows += [
        "",
        "## 方向、成本和交易机会",
        "",
        f"六币平均涨跌方向在 {m['timestamps']} 个时点上的准确率，训练集多数方向为 {100 * m['prior']:.2f}%，上轮模型为 {100 * m['peer']:.2f}%，新模型为 {100 * m['tide']:.2f}%。",
        f"新模型预测六币平均涨跌幅的平均绝对误差 {m['tide_mae']:.2f} 基点，上轮 {m['peer_mae']:.2f} 基点。用于决策的是扣除延迟偏差后的收益预测，独立方向分类头的准确率为 {100 * m['sign_head']:.2f}%。",
        f"常规档毛额 {fmt(b['gross'])}，扣手续费 {fmt(b['fee'])} 和滑点 {fmt(b['slip'])} USDT。按所设费率，单笔毛涨幅要超过约 0.5013% 才能覆盖成本。",
        "成交前还须覆盖原有风险余量。原模型的六项概率限制和陌生环境否决继续生效。每个时点只选一个通过全部检查的标的。",
        "",
        "|阶段|原模型候选|原模型时点|新模型候选|新模型时点|",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("eligible", "可选"),
        ("up", "预期上涨"),
        ("cost", "覆盖交易成本"),
        ("reserve", "留足风险余量"),
        ("safe", "风控通过"),
        ("pick", "择一"),
        ("traded", "实际模拟成交"),
    ):
        x, y = (r["funnel"][k]["steps"][key] for k in ("peer", "tide"))
        rows.append(f"|{label}|{x['rows']}|{x['times']}|{y['rows']}|{y['times']}|")
    rows += ["", "## 交易差额分解", ""]
    for level, title in (("base", "常规"), ("stress", "压力")):
        a = r["attribution"][level]
        rows.append(
            f"{title}档新增 {a['added']} 次入场，净额 {fmt(a['added_net'])} USDT。去掉 {a['removed']} 次原入场，原净额 {fmt(a['removed_net'])} USDT。同刻改选产生 {fmt(a['reranked_gain'])} USDT 差额。合计比原选币策略多 {fmt(a['gain'])} USDT，剔除差额最大的一周后差额为 {fmt(a['gain_ex_top'])} USDT。"
        )
    rows += [
        "",
        "## 分月结果",
        "",
        "|月份|原选币笔数|原净额|新方案笔数|新净额|新回撤 %|压力净额|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for period, rec in r["monthly"].items():
        a = rec["peer"]["books"]["base"]["book"]
        y = rec["tide"]["books"]
        z = y["base"]["book"]
        rows.append(
            f"|{period}|{a['tickets']}|{fmt(a['net'])}|{z['tickets']}|{fmt(z['net'])}|{fmt(z['drawdown_pct'])}|{fmt(y['stress']['book']['net'])}|"
        )
    rows += [
        "",
        "## 核验",
        "",
        f"与上轮模型的直接对照共 {old_arm['metrics']['traded']} 笔。验收有 {len(verdict['failures'])} 个条件未通过，明细见 result.json 的 verdict.failures。",
        "保留每月不少于 30 笔、回撤不超过 2%、扣成本后盈利、最佳周剔除及风险预测等门槛，另查市场方向、新增交易净额和选币贡献。数据、模型、账本及测试均有独立摘要。原始预测在 forecasts.npz，两套成交记录在 peer.jsonl 和 tide.jsonl。",
        "",
    ]
    return "\n".join(rows).encode("utf8")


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
    stage = "tide16-validation"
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
            "peer.jsonl",
            "direction.jsonl",
            "tide.jsonl",
            "tide_feedback.jsonl",
            "verified.json",
            "REPORT.md",
            "archives.json",
            "replicas.json",
            "test-proof.json",
        )
    ]
    previous = d.read(ROOT / "replicas.json")["receipt"]
    family = "tide16-weights"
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
