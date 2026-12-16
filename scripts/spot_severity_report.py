"""Build a local, reproducible Chinese research report and a compact monthly CSV."""

import csv
import io

from scripts import spot_model_store as store
from scripts import spot_severity_fit as fit
from scripts import spot_tail_data as d

ROOT = fit.ROOT
ARMS = {
    "old": "原选币模型",
    "old_one": "原模型每时点限选一个",
    "roles_memory": "双模型＋历史记忆",
    "joint": "新联合模型",
}
PANELS = {
    "cross": "新币种组 · 2026 年 1–11 月",
    "recent": "原六币新日期 · 12 月 1–13 日（UTC）",
}
check = store.require


def pct(value):
    return "无" if value is None else f"{value * 100:.2f}%"


def money(value):
    return "无" if value is None else f"{value:+.4f}"


def outcome(x):
    if x["tickets"] == 0:
        return "没有交易"
    return "盈利" if x["net"] > 0 else ("亏损" if x["net"] < 0 else "持平")


def incident_text():
    orig = d.read(ROOT / "incident.json")
    rerun = d.read(ROOT / "incident-recheck.json")["row"]
    clocks = d.read(ROOT / "incident-clock.json")
    check(clocks["case_sha256"] == store.digest(ROOT / "incident.json"), "case hash")
    info = orig["realized"]["cashflows_usdt"]["base"]
    legacy, guard = orig["legacy"], orig["role_guard"]
    tail = orig["independent_tail"]
    book = clocks["minutes_to_predecision_bp"]
    change = book["UNIUSDT"]
    case = orig["ticket"]
    causes = []
    if rerun["joint_net"] <= 0:
        causes.append("预计扣成本收益不为正")
    if rerun["fresh_extreme"] >= 0.25:
        causes.append("深跌评分达到 25%")
    action = "仍会放行" if not causes else "会拦截，原因是" + "、".join(causes)
    broad = (
        sum(
            orig["market_paths"][sym]["postentry"]["exit"]["signed_bp"]
            for sym in ("BTCUSDT", "ETHUSDT")
        )
        / 200
    )
    buffer = 25 * rerun["joint_net"] / 10000
    return [
        "## 11 月 UNI 复盘",
        "北京时间 2026 年 11 月 24 日零时决策，按下一分钟收盘价买入，持有四小时。下列金额均为模拟值。",
        f"- 买入前四小时 UNI 涨 {change['240'] / 100:.2f}%，最近一小时 {change['60'] / 100:+.2f}%。末 15 分钟 BTC、ETH、UNI 分别变化 "
        + "、".join(
            f"{book[s]['15'] / 100:+.2f}%" for s in ("BTCUSDT", "ETHUSDT", "UNIUSDT")
        )
        + "。这些数据能说明当时动量转弱，不能解释外部事件。",
        f"- 原选币模型预测毛收益 {legacy['predicted_gross_bp'] / 100:+.3f}%，计入成本剩 {legacy['predicted_net_bp']:.2f} 基点。两项风险调整再扣 {guard['risk_charge_bp']:.2f} 基点，剩 {guard['margin_bp']:.2f} 基点，仍大于零。",
        f"- 原风控模型自己的预测只有 {tail['predicted_gross_bp'] / 100:+.3f}%，扣成本后为 {tail['predicted_net_bp']:.2f} 基点。它的独立决策不会买入。旧分工没有使用这个收益判断，也没有用第 90 分位的 {tail['adverse_q90_bp'] / 100:.2f}% 跌幅作为硬性门槛。",
        f"- 原风控的 3% 深跌评分 {pct(guard['p_adverse_at_least_300bp'])}。64 个相似交易日中有 {guard['votes_at_least_300bp']} 个深跌。按 75% 和 25% 加权后为 {pct(guard['mixed_probability'])}，低于 25%。距离 {guard['radius']:.3f} 也未超出 {guard['novelty_limit']:.3f} 上限。",
        f"- 实际买价 {case['entry']:.3f}，卖价 {case['exit']:.3f}。期间最深下跌 {orig['realized']['adverse_close_bp'] / 100:.2f}%，毛额 {money(info['gross'])}，手续费 {info['fees']:.4f}，滑点 {info['slippage']:.4f}，净额 {money(info['net'])} USDT。",
        f"- **相同输入下，新联合模型{action}。** 新网络单独预计 {rerun['fresh_pred'] / 100:+.3f}%，与原预测等权后预计扣成本 {rerun['joint_net'] / 100:+.3f}%，新深跌评分 {pct(rerun['fresh_extreme'])}。该笔是已知案例，不计入两组新成绩。",
        "",
        f"按 25 USDT 换算，联合预测的净额为 {buffer:+.5f} USDT。大盘下跌、震荡和上涨评分分别为 {pct(rerun['fresh_bear'])}、{pct(rerun['fresh_neutral'])}、{pct(rerun['fresh_bull'])}，随后 BTC、ETH 四小时平均变化 {broad:+.2f}%。这只解释当时的评分与放行条件，未用该例调整门槛。",
        "",
        "[原始证据](incident.json) · [短期动量](incident-clock.json) · [新模型复算](incident-recheck.json)",
        "",
    ]


def panel_text(key, r, verified, output):
    data = r["independent"]
    n = data["decision_count"]
    books = data["books"]
    risk = r["risks"]
    joint = books["joint"]["base"]
    base = books["roles_memory"]["base"]
    change = data["changes"]["base"]["roles_memory_to_joint"]
    f = risk["filter"]
    attr = r["attribution"]["joint"]["base"]
    states = risk["market"]
    msg = [
        f"## {PANELS[key]}",
        (
            f"共 {n:,} 个决策时点、{r['eligible']:,} 个可交易标的观测。"
            f"本组验收{'通过' if r['verdict']['passed'] else '未通过'}。"
        ),
    ]
    msg.extend(
        [
            "",
            "| 方案 | 成交 | 胜单 | 净额 | 净收益率 | 最大回撤 | 滑点翻倍净额 | 去最佳周净额 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm, label in ARMS.items():
        b = books[arm]["base"]
        msg.append(
            f"| {label} | {b['tickets']} | {b['wins']} | {money(b['net'])} | {b['return_pct']:+.4f}% | {b['drawdown_pct']:.4f}% | {money(books[arm]['stress']['net'])} | {money(b['without_best_week'])} |"
        )
    kept = joint["excluded_best_week"]
    sensitivity = (
        f"移除 {kept['removed_week']} 后余 {kept['tickets']} 笔，净额 {money(kept['net'])} USDT，重算最大回撤 {kept['drawdown_pct']:.4f}%。"
        if kept
        else "活跃周少于两周，无法评估剔除最佳周后的盈利能力。"
    )
    delta = verified["weekly_change"]
    msg.extend(
        [
            "",
            f"- 联合模型毛额 {money(joint['gross'])}，扣除手续费 {joint['fee']:.4f}、滑点 {joint['slip']:.4f} 后净额 {money(joint['net'])} USDT。{sensitivity}",
            f"- 单独移除最赚钱一笔的净额为 {money(attr['without_best_ticket'])}，移除收益最高币种后的净额为 {money(attr['without_best_asset'])}。同时点同投入等权篮子净额 {money(r['total']['joint']['books']['basket']['base']['net'])}。",
            (
                f"- 与双模型＋历史记忆相比，账面净额差 {money(joint['net'] - base['net'])} USDT，最大回撤差 {joint['drawdown_pct'] - base['drawdown_pct']:+.4f} 个百分点。"
                f"各笔持有时间相加，对照共 {base['held_ticket_hours']} 小时，新模型共 {joint['held_ticket_hours']} 小时，不能把全部回撤变化归因于预测质量。"
            ),
            (
                f"- 对照 {f['original']} 笔，保留 {f['joint']} 笔。仅因收益不足取消 {f['net_only']} 笔，仅因深跌风险取消 {f['risk_only']} 笔，两项均不符 {f['both']} 笔。"
                f"共避开亏损 {abs(change['removed']['losses']):.4f}，也错过盈利 {change['removed']['gains']:.4f} USDT。"
            ),
            f"- 同周比较，{delta['scheduled']} 周中有 {delta['better']} 周优于对照、{delta['worse']} 周落后，其余持平。",
        ]
    )
    if delta["resample_95"] is not None:
        lo, hi = delta["resample_95"]
        msg.append(
            f"- 将零交易周也纳入，以 UTC 周为单位同步抽取两组的净额差 5,000 次，95% 描述性区间 [{lo:+.4f}, {hi:+.4f}] USDT。多周相关性可能影响该区间，不能当作未来收益保证。"
        )
    msg.extend(["", "### 预测是否更准", ""])
    full = risk["forecasts"]["all"]
    mag = risk["amplitude"]
    msg.extend(
        [
            f"- 全部标的的有方向收益预测绝对误差均值，原模型 {full['old']['mae_bp']:.2f}、新网络 {full['fresh']['mae_bp']:.2f}、等权联合 {full['joint']['mae_bp']:.2f} 基点。只预测绝对波动时，新网络误差 {mag['mae_bp']:.2f}，校准期中位数对照 {mag['constant_mae_bp']:.2f} 基点。"
        ]
    )
    for k, title in (("original", "对照买点"), ("joint", "新模型留下的买点")):
        item = risk["forecasts"][k]
        if item["rows"]:
            msg.append(
                f"- {title}共 {item['rows']} 笔，原模型预计平均 {item['old']['mean_bp'] / 100:+.3f}%，新网络 {item['fresh']['mean_bp'] / 100:+.3f}%，等权联合 {item['joint']['mean_bp'] / 100:+.3f}%，实际平均 {item['actual_bp'] / 100:+.3f}%（均为扣费前）。"
            )
    msg.extend(
        [
            "",
            "| 深跌风险模型 | 实际深跌 | 提前命中 | 漏报 | 误报 | 召回率 | 精确率 | Brier 误差 ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, label in (("tail", "上一轮风险网络"), ("fresh", "新风险网络")):
        s = risk["tail"][k]
        msg.append(
            f"| {label} | {s['events']} | {s['caught']} | {s['missed']} | {s['false_alarms']} | {pct(s['recall'])} | {pct(s['precision'])} | {s['brier']:.6f} |"
        )
    msg.extend(
        [
            "",
            "深跌指入场后四小时内出现至少 3% 的分钟收盘跌幅。风险统计使用全部可交易观测，包含没有买入的时点。风险评级命中数不能直接当作避开的亏损交易数。",
            (
                f"大盘类别按 BTC 和 ETH 未来四小时平均涨跌划分，±0.5% 以内含边界为震荡。预测只读取此前的行情。"
                f"每时点计一次，分类准确率 {pct(states['accuracy'])}，按校准期最多类别恒定预测为 {pct(states['prior_accuracy'])}。"
                f"三类概率 Brier 误差 {states['brier']:.5f}，校准期固定分布 {states['prior_brier']:.5f}。预测的下跌、震荡、上涨次数为 {states['forecast_counts']}。"
            ),
            "",
            "### 月份明细",
            "",
            "| UTC 月份 | 对照成交 | 对照净额 | 新版成交 | 新版净额 | 新版最大回撤 | 压力净额 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for period, details in r["monthly"].items():
        old = details["roles_memory"]["books"]["signal"]["base"]
        fresh = details["joint"]["books"]["signal"]
        b = fresh["base"]
        msg.append(
            f"| {period} | {old['tickets']} | {money(old['net'] or 0)} | {b['tickets']} | {money(b['net'] or 0)} | {b['drawdown_pct'] or 0:.4f}% | {money(fresh['stress']['net'] or 0)} |"
        )
        for arm, title in ARMS.items():
            for level, price in details[arm]["books"]["signal"].items():
                output.writerow(
                    [
                        key,
                        period,
                        title,
                        level,
                        price["tickets"],
                        *[
                            round(price[k] or 0, 9)
                            for k in (
                                "gross",
                                "fee",
                                "slip",
                                "net",
                                "return_pct",
                                "drawdown_pct",
                            )
                        ],
                        price["best_week"] or "",
                        price["without_best_week"],
                    ]
                )
    msg.extend(
        [
            "",
            f"[逐笔记录]({key}/tickets.jsonl) · [完整评分与未通过项目]({key}/result.json) · [封存预测]({key}/forecasts.npz)",
            "",
        ]
    )
    return msg


def main():
    p, spec = fit.validated()
    receipt = d.read(ROOT / "verified.json")
    check(
        receipt["protocol"] == fit.LOCK
        and receipt["model"] == store.digest(fit.OUT / "model.json")
        and receipt["case"] == store.digest(ROOT / "incident-recheck.json"),
        "unverified inputs",
    )
    csvbuf = io.StringIO(newline="")
    writer = csv.writer(csvbuf)
    writer.writerow(
        [
            "组别",
            "UTC月",
            "模型",
            "成本档",
            "成交",
            "毛额USDT",
            "手续费USDT",
            "滑点USDT",
            "净额USDT",
            "收益率百分数",
            "最大回撤百分数",
            "最佳周",
            "去最佳周净额USDT",
        ]
    )
    rows = spec["data"]["rows"]
    members = spec["members"]
    text = [
        "# GPU 收益幅度、极端风险和行情环境复验",
        "",
        "**联合验收"
        + ("通过" if receipt["joint_pass"] else "未通过")
        + "。** 离线现货研究，未接账户、未送单、未切换工作台模型。",
        "",
        "| 样本 | 对照净额 | 新模型净额 | 新模型最大回撤 | 去最佳周净额 | 压力净额 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    panels = []
    for key, label in PANELS.items():
        proof = receipt["panels"][key]
        check(
            proof["sha256"] == store.digest(ROOT / key / "result.json")
            and proof["reconciled"],
            "results not verified",
        )
        result = d.read(ROOT / key / "result.json")
        records = result["independent"]["books"]
        b = records["joint"]["base"]
        text.append(
            f"| {label} | {money(records['roles_memory']['base']['net'])} | {money(b['net'])} | {b['drawdown_pct']:.4f}% | {money(b['without_best_week'])} | {money(records['joint']['stress']['net'])} |"
        )
        panels.extend(panel_text(key, result, proof, writer))
    text.extend(
        [
            "",
            "各组、各模型独立从 400 USDT 起算，基础档每笔 25 USDT。每边按 0.10% 手续费、0.15% 滑点模拟。压力档保持成交数量不变，单边滑点增加到 0.30%。收益已扣双边成本。无成交时按现金净变动和回撤 0 展示；少于两个活跃周时，去最佳周一栏为无。",
            "",
        ]
    )
    text.extend(incident_text())
    text.extend(
        [
            "## GPU 训练与对照",
            "",
            f"- {spec['gpu']}，PyTorch {spec['torch']}，CUDA {spec['cuda']}。保留上轮编码器并独立续训 {len(members)} 个成员，每个 {p['epochs']} 轮，合计 {sum(r['steps'] for r in members):,} 次更新。选中轮次为 {[r['selected_epoch'] for r in members]}，每块盘共 {sum(r['replicas_per_disk'] for r in members)} 个检查点。CPU 与 GPU 导出复算的最大差值 {max(r['max_parity'] for r in members):.3g}。",
            f"- 训练 {rows['fit']:,} 条，覆盖 2020 年 10 月至 2024 年 4 月。训练期间按小时采样，4 小时标签有重叠。按 2025 年一季度 {rows['select']:,} 条选择模型，用 2025 年 4–9 月 {rows['calibrate']:,} 条做独立校准。后两段及复验都按四小时网格，同一月内持有期不重叠。",
            "- 在原有 24 小时行情编码上补充市场广度、趋势减速、相对强弱、波动变化和主动买卖量。网络估计三种市场环境的概率，对相应专家的收益预测加权，同时学习绝对涨跌幅、下行路径和极端事件。极端样本在损失中权重为 3，预测先抵消权重产生的偏移，再用历史校准集调整。",
            "- 对照为不变的双模型＋历史记忆。已用原十、十一月全部 350 个决策时点复算，2,100 个历史邻居事件率和 94 笔各组原票据均对账。新方案只能取消对照买点，不能新增、替补或加仓。原选币预测与新网络的有方向收益等权，联合预测必须覆盖成本，且新网络深跌评分须低于 25%。",
            "- 先锁定协议、训练并备份，再读取两组新行情。新币种组为 COMP、CRV、HBAR、INJ、SAND、ZEC，原六币为 BCH、BNB、DOT、LTC、TRX、UNI。BTC 和 ETH 只提供背景与大盘标签。新币种组的日历与其他研究有重叠，不能宣称所有日期均从未见过。12 月新日期组只有 13 天，不能外推年化表现。两组分开计分。",
            "- 价格来自[币安公开历史档案](https://github.com/binance/binance-public-data)，按官方校验文件及逐分钟时钟核验。每个月单独预热，首个信号在该月开始 28 小时后，按下一分钟收盘价入场及 4 小时后收盘价退出。逐分钟计算账户权益回撤，不含分钟内极值和真实盘口排队。单位 1 基点为 0.01%。",
            "- 验收保留每月覆盖率至少 80%、至少 30 笔、两档成本均胜现金和同时点等额篮子、回撤不超 2% 等条件。每组还要胜过对照，剔除最佳周、最佳单笔后仍盈利，并通过预测误差和风险识别要求。完整门槛见[锁定方案](protocol.json)。",
            "",
        ]
    )
    text.extend(panels)
    text.extend(
        [
            "## 核对入口",
            "",
            "[逐月 CSV](monthly.csv) · [权重与指标](models/model.json) · [原模型一致性](parity.json) · [独立账本回执](verified.json)",
            "",
            "在原工程目录执行下列命令即可断网复核已保存的输出。复核会自动比较非系统盘可用空间，不会重新训练或发送订单。",
            "",
            "```powershell",
            "python -B -m scripts.spot_severity_finish",
            "```",
            "",
            f"方案摘要 `{fit.LOCK}`。模型摘要 `{receipt['model']}`。",
            "",
        ]
    )
    store.publish_file(ROOT / "monthly.csv", data=csvbuf.getvalue().encode("utf-8-sig"))
    store.publish_file(ROOT / "REPORT.md", data="\n".join(text).encode("utf-8"))


if __name__ == "__main__":
    main()
