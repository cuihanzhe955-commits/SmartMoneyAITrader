"""Write a Chinese comparison only after exact offline re-read, then replicate."""

from pathlib import Path

from scripts import spot_model_backup as backup
from scripts import spot_model_release as release
from scripts import spot_model_store as store
from scripts import spot_peer_eval as ev
from scripts import spot_peer_fit as fit
from scripts import spot_swing_report as old
from scripts import spot_tail_data as d

ROOT = fit.ROOT
check = store.require
fmt = old.fmt


def report(p, r):
    detail = r["challengers"]["peer"]
    totals = detail["books"]
    original = r["baseline"]
    check(
        r["execution"] == "none"
        and not r["promotion"]
        and not any(p["permissions"].values()),
        "unexpected execution",
    )
    v = r["verdict"]
    status = (
        "通过这一组历史样本门槛，仍需独立前向验证"
        if v["passed"]
        else "未通过盈利验收，保留原模型"
    )
    b = totals["base"]["book"]
    links = "、".join(p["targets"])
    controls = [
        ("原始 4h", original["short"]["old"]),
        ("双模型 + 记忆 4h", original["short"]["roles_memory"]),
        ("联合过滤 4h", original["short"]["joint"]),
        ("上一代 12h", {k: x["book"] for k, x in original["long"]["swing"].items()}),
        (
            "固定版 12h",
            {k: x["book"] for k, x in r["challengers"]["static"]["books"].items()},
        ),
        (
            "延迟纠偏 12h",
            {k: x["book"] for k, x in r["challengers"]["adaptive"]["books"].items()},
        ),
        ("同刻等额六币基准", {k: x["basket"] for k, x in totals.items()}),
        ("同刻 GPU 排序 12h", {k: x["book"] for k, x in totals.items()}),
    ]
    content = [
        "# 12 小时现货回测 · 固定入场时间的选币实验",
        "",
        f"**{status}。** 仅用于离线研究，没有自动切换模型或发送订单。",
        "",
        f"排序模型扣成本后净额为 {fmt(b['net'])} USDT，最大回撤 {fmt(b['drawdown_pct'])}%，去掉最佳周后为 {fmt(b['without_best_week'])} USDT。",
        "",
        "## 比较口径",
        "",
        (
            f"按时间封存模型后下载 {links} 的 2025 年 10 月至 2026 年 11 月月度分钟线。BTC、ETH 仅用作背景，日期与旧研究有重叠。"
            "这是跨标的复验，同一时期内不同资产的表现可能相关。数据取自[币安公开历史归档](https://github.com/binance/binance-public-data)，已检查文件哈希、分钟覆盖和价格路径。"
        ),
        (
            "所有方案从 400 USDT 开始。每笔基础预算为 25 USDT。单边手续费 0.10%，常规滑点每边 0.15%，压力滑点每边 0.30%，压力档保持基础数量。最大回撤来自逐分钟可清算净值。"
            "等额六币按同样总额拆分，仅作数学对照，未验证小额拆单能否成交。手续费与滑点是回测假设，未建模队列和订单簿深度。"
        ),
        (
            "每月先预热，按 UTC 每四小时检查一次。延迟纠偏只读取已成熟的反馈。新排序不改动该策略的交易时间、持有时长、仓位、成本和风险否决条件。"
            "以决策时间的 ISO 周统计，去掉最佳周时剔除其全部成交，随后重算净值，不补入原本被拒绝的交易。"
        ),
        "",
        "## 汇总",
        "",
        "|方案|成本|笔数|净额 USDT|净收益 %|最大回撤 %|去掉最佳周净额|去掉后回撤 %|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, books in controls:
        for level, cn in (("base", "常规"), ("stress", "压力")):
            z = books[level]
            removed = (z.get("excluded_best_week") or {}).get("drawdown_pct")
            content.append(
                f"|{label}|{cn}|{z['tickets']}|{fmt(z['net'])}|{fmt(z['return_pct'])}|{fmt(z['drawdown_pct'])}|{fmt(z['without_best_week'])}|{fmt(removed)}|"
            )
    quality = detail["metrics"]
    content.extend(
        [
            "",
            "## 到底是选币还是择时",
            "",
            (
                f"总计 {b['tickets']} 次入场，其中 {quality['multi']} 次有多个选择，{quality['changed']} 次实际更换了币种。"
                f"常规档毛额 {fmt(b['gross'])}，手续费 {fmt(b['fee'])}，滑点 {fmt(b['slip'])} USDT。"
            ),
            (
                "新模型学习同一时点六个币的相对收益和两两排序。方向、市场判断与风险仍由冻结的延迟纠偏方案给出。"
                "被选中的标的仍须满足扣成本、扣风险余量后的预期净额大于零。"
            ),
            f"六币预测的两两排序得分为 {fmt(100 * r['relative_quality']['pair_accuracy'])}%，并列按半分计算。",
        ]
    )
    for level, cn in (("base", "常规"), ("stress", "压力")):
        x = r["matched"][level]
        content.append(
            f"{cn}档比原纠偏版多赚 {fmt(x['net_gain'])} USDT。去掉选币贡献最高的一周后，差额为 {fmt(x['gain_without_strongest_week'])} USDT。负值表示落后。"
        )
    content.extend(
        [
            "",
            "## 分月结果",
            "",
            "|月份|入场|多选|更换|原纠偏净额|排序后净额|排序后回撤 %|压力净额|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for u, q in r["monthly"].items():
        m = q["peer"]["metrics"]
        old = q["adaptive"]["books"]["base"]["book"]
        reg = q["peer"]["books"]["base"]["book"]
        stress = q["peer"]["books"]["stress"]["book"]
        content.append(
            f"|{u}|{m['traded']}|{m['multi']}|{m['changed']}|{fmt(old['net'])}|{fmt(reg['net'])}|{fmt(reg['drawdown_pct'])}|{fmt(stress['net'])}|"
        )
    content += [
        "",
        "## 核验与边界",
        "",
        "保留每月样本量、正收益、预测质量、尾部风险、对照收益、剔除最佳周和不超过 2% 回撤等原有门槛。另要求至少 30 次多选机会、12 个活跃周，且两档成本下剔除选币贡献最大周后仍优于原纠偏策略。",
        f"未通过项目共 {len(v['failures'])} 项。详见 result.json 中的 verdict.failures。",
        (
            "原始预测见 forecasts.npz，原始信号和交易见 short.jsonl、long.jsonl、challengers.jsonl、peer.jsonl。反馈时钟见 feedback.jsonl。"
            "所有交易均按独立解析的分钟收盘价重新核算，成交记录与净值一致才生成验证结果。"
        ),
        "",
    ]
    return "\n".join(content).encode("utf-8")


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
    stage = "peer15-validation"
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
            "verified.json",
            "REPORT.md",
            "archives.json",
            "replicas.json",
            "test-proof.json",
        )
    ]
    previous = d.read(ROOT / "replicas.json")["receipt"]
    family = "peer15-weights"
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
