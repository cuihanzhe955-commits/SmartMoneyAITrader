"""Disjoint December day. No recalibration, pooled scoring or best-week claims."""

from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_tide_day as day
from scripts import spot_tide_eval as ev
from scripts import spot_tide_fit as fit
from scripts import spot_tide_policy as policy
from scripts import spot_tide_report as report

ROOT = fit.ROOT
check = store.require
read = fit.d.read
fmt = report.fmt


def context():
    p, spec = fit.validated()
    parent = read(ROOT / "research-receipt.json")
    verified = read(ROOT / "verified.json")
    check(
        parent["verified"]
        and verified["reconciled"]
        and parent["report"] == store.digest(ROOT / "REPORT.md")
        and verified["result"] == store.digest(ROOT / "result.json")
        and read(ROOT / "result.json")["forecasts"]
        == store.digest(ROOT / "forecasts.npz"),
        "unverified monthly source",
    )
    return p, spec, parent


def fetch():
    p, _, _ = context()
    record = day.fetch(p)
    print("supplemental historical API chunks", len(record["files"]), flush=True)


def previous():
    with np.load(ROOT / "forecasts.npz", allow_pickle=False) as z:
        return {
            key: z[key]
            for key in ("timestamp", "anchor_pred", "swing_truth", "tide_pred")
        }


def delayed(history, stamps, key):
    # All three observation times precede the first new realized 12-hour outcome.
    old = history["timestamp"].reshape(-1, 8)
    t = old[:, 0]
    check(
        np.all(old == t[:, None])
        and np.all(np.diff(t) > 0)
        and len(stamps) == 3
        and np.array_equal(np.diff(stamps), [14400000] * 2)
        and t[-1] + 721 * 60000 <= stamps[0],
        "invalid disjoint day clock",
    )
    forecasts = history[key].reshape(-1, 8)
    gross = history["swing_truth"].reshape(-1, 8)
    check(
        forecasts.shape == gross.shape == old.shape
        and np.isfinite(forecasts).all()
        and np.isfinite(gross).all(),
        "invalid prior source",
    )
    offsets = []
    for now in stamps:
        usable = (
            (t >= now - 28 * 86400000)
            & (t + 721 * 60000 <= now)
            & np.isin(t // 3600000 % 24, [4, 16])
        )
        error = (forecasts[usable] - gross[usable])[:, fit.model.TARGETS].mean(1)
        offsets.append(
            float(np.clip(np.clip(error, -300, 300).sum() / (len(error) + 14), 0, 100))
        )
    return np.array(offsets)


def score(p, spec, batch, history):
    timestamps, paths, v, _ = batch
    start = ev.old.origin_of(p, "recent", p["days"][-1]) + 4 * 86400000
    check(
        np.array_equal(timestamps, start + np.arange(3) * 14400000),
        "wrong date or warmup trade",
    )
    prior = spec["data"]["prior"]
    old = delayed(history, timestamps, "anchor_pred")
    new = delayed(history, timestamps, "tide_pred")
    ancestor, _ = policy.anchor.measure(timestamps, paths, v, old, p["assets"], prior)
    prev, log1 = policy.peer.measure(timestamps, paths, v, old, p["assets"], ancestor)
    _, candidate, _, log2, trace = policy.measure(
        timestamps, paths, v, new, p["assets"], prior
    )
    check(
        max(prev["metrics"]["traded"], candidate["metrics"]["traded"]) <= 1,
        "overlap on single day",
    )
    result = {
        "day": p["days"][-1],
        "clock": timestamps.tolist(),
        "peer": prev,
        "tide": candidate,
        "funnel": trace,
        "feedback": {"peer": old.tolist(), "tide": new.tolist()},
        "market": policy.market_metrics(v, old, new, spec["market_up_prior"]),
        "diagnostic_only": True,
        "execution": "none",
        "promotion": False,
    }
    tickets = [
        {**ticket, "arm": key}
        for key, items in (("peer", log1), ("tide", log2))
        for ticket in items
    ]
    return result, tickets


def evaluate():
    import torch

    p, spec, parent = context()
    bars, tape = day.read(p)
    unit = p["days"][-1]
    item, coverage = ev.batch(
        torch, ev.build(torch, spec), p, "recent", unit, bars, tape
    )
    history = previous()
    result, journal = score(p, spec, item, history)
    prices = day.independent_closes(p)
    check(np.array_equal(prices, bars), "supplemental closing price discrepancy")
    rebuilt = ev.reconstruct(
        p, "recent", None, item[2], {unit: {"coverage": coverage}}, prices
    )[unit]
    again, rows = score(p, spec, rebuilt, history)
    check(
        store.encode(again) == store.encode(result)
        and ev.old.journal_bytes(journal) == ev.old.journal_bytes(rows),
        "mismatched day ledger",
    )
    store.publish_file(ROOT / "day-tickets.jsonl", data=ev.old.journal_bytes(journal))
    result.update(
        coverage=coverage,
        ledger=store.digest(ROOT / "day-tickets.jsonl"),
        forecasts=fit.base.export.publish_npz(ROOT / "day-forecasts.npz", item[2]),
        binding=store.digest(ROOT / "daily-history.json"),
        reconciled=True,
    )
    store.publish_file(ROOT / "day-result.json", data=store.encode(result))
    lines = [
        f"# {unit} UTC 单日历史检查",
        "",
        "12 月 11—14 日仅作指标预热。12 月 15 日完整覆盖 12 小时未来路径的决策时点共三个，分别为 UTC 00、04、08 时。每个方案至多一笔交易。",
        "行情来自[币安公开历史接口](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md)，逐分钟检查时序，两个解析器核对同一份响应。保存本地 SHA-256，无官方归档校验和。",
        "使用与月度回测相同的冻结权重、成本和风控。延迟纠偏只用月度研究已成熟的可用历史，预热期不更新反馈。单日不并入主结果，不计算剔除最佳周，不作盈利验收。",
        "",
        "|方法|笔数|常规净额 USDT|最大回撤 %|压力净额 USDT|",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, label in (("peer", "原选币"), ("tide", "新模型")):
        z = result[arm]["books"]
        b = z["base"]["book"]
        lines.append(
            f"|{label}|{b['tickets']}|{fmt(b['net'])}|{fmt(b['drawdown_pct'])}|{fmt(z['stress']['book']['net'])}|"
        )
    store.publish_file(ROOT / "DAY.md", data=("\n".join(lines) + "\n").encode("utf8"))
    files = day.paths(p) + [
        ROOT / n
        for n in (
            "day-tickets.jsonl",
            "day-result.json",
            "day-forecasts.npz",
            "DAY.md",
            "research-receipt.json",
        )
    ]
    family = "tide16-day"
    check(
        len(files) == len(set(files)) == 86
        and all(not Path(k).is_absolute() for k in files),
        "day backup manifest",
    )
    receipt = fit.inputs_parent(
        parent["receipt"], family, "tide16-validation", sorted(files)
    )
    a, b = report.backup.open_pair()
    book = report.release.checked_release(a, receipt)
    version = book[family]["version"]
    check(
        a.root.drive != b.root.drive
        and report.release.checked_release(b, receipt) == book
        and a.verify(version) == b.verify(version)
        and set(a.manifest(version)["files"]) == {s.as_posix() for s in files},
        "day backup check",
    )
    store.publish_file(
        ROOT / "day-receipt.json",
        data=store.encode(
            {
                "verified": True,
                "receipt": receipt,
                "version": version,
                "family": family,
                "execution": "none",
                "promoted": False,
                "diagnostic_only": True,
                "report": store.digest(ROOT / "DAY.md"),
            }
        ),
    )
    print("day verified", unit, "no deployment", flush=True)
