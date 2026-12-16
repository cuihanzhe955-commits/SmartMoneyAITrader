"""Single-use, low-priority net-profit research. It never connects to an exchange account."""

from __future__ import annotations

import os
import time
from pathlib import Path

from scripts import spot_netprofit_daily as daily
from scripts import spot_netprofit_data as data
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as train
from scripts import spot_shadow_data as ds

ROOT = data.ROOT
check = ds.check


def safe_inputs(p):
    frozen = data.d.load_json(ROOT / "before.json")
    for file, digest in frozen["ongoing"].items():
        check(ds.digest(data.d.ROOT / file / "run.json") == digest, "observer changed")
    check(ds.digest(data.hd.ROOT / "six/model.json") == p["old_exact"], "original model manifest")
    for module in [
        "spot_shadow_gpu.py",
        "spot_shadow_horizon_data.py",
        "spot_shadow_horizon.py",
        "spot_amplitude_forward.py",
        "spot_amplitude_eval.py",
        "spot_shadow_horizon_score.py",
        "spot_shadow_tail_data.py",
        "spot_shadow_train.py",
        "spot_shadow_data.py",
        "spot_amplitude_train.py",
        "weekly_learning_model.py",
    ]:
        filename = "scripts/" + module
        check(ds.digest(filename) == frozen["files"][filename], "frozen dependency changed")
    return {file.name: ds.digest(file) for file in sorted(Path("scripts").glob("spot_netprofit*.py"))}


def event(stage, **fields):
    print(stage, fields, flush=True)
    with (ROOT / "events.jsonl").open("ab") as f:
        f.write(ds.encode({"at": ds.ms(), "stage": stage, **fields}) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def number(v, unit=""):
    return "未验证" if v is None else f"{v:+.4f}{unit}"


def text_report(first, recent):
    titles = {
        "net": "净收益目标模型",
        "old": "六成员原基线",
        "amplitude_new_raw": "上一轮未校准",
        "amplitude_new": "上一轮已校准",
    }
    out = [
        "Smart Money AI Trader | 以成本后净收益训练的 GPU 模型",
        "",
        "验证门槛  "
        + ("达到历史研究条件，仍需独立前向验证" if first["gate"]["passed"] else "未通过，不晋级"),
        "未调用账户、下单接口或真实资金。结果只表示历史收盘价模拟。",
        "每组 400 USDT，每币固定 25 USDT，双边各收取 0.10% 手续费加 0.15% 滑点。压力档单边滑点 0.30%。",
        "持有 240 分钟，按每分钟收盘清算价值计算回撤。无成交的项目显示未验证。",
        "对照按相同时间、相同总仓位分配给全部八个币种。所有收益均为区间收益，无年化推算。",
    ]
    for report, title in [
        (first, "主验证  2024 年 1 至 4 月，仅使用 2023 年 4 至 12 月重新训练两套模型"),
        (recent, "补充验证  2026 年 12 月 1 至 12 日，使用原始权重和同训练期新模型"),
    ]:
        out.extend(["", title])
        if not report:
            out.append("缺少可核验的全套日档或复验未完成，见 events.jsonl。")
            continue
        out.append(
            f"共 {report['timestamps']} 个时点，{report['labels']} 个预测。逐笔及回撤已按两种成本独立对账。"
        )
        for name, row in report["results"].items():
            a = row["books"]["signal"]["base"]
            b = row["books"]["signal"]["stress"]
            out.extend(
                [
                    f"{titles[name]}  {a['tickets']} 笔，{a['groups']} 个入场时点",
                    f"  毛损益 {number(a['gross'])}，手续费 {a['fee']:.4f}，滑点 {a['slip']:.4f} USDT",
                    f"  净额 {number(a['net'])} USDT，收益率 {number(a['return_pct'], '%')}，最大回撤 {number(a['drawdown_pct'], '%')}",
                    f"  双倍滑点净额 {number(b['net'])}，去掉最佳周 {number(a['without_best_week'])}，等仓位篮子 {number(row['books']['basket']['base']['net'])} USDT",
                ]
            )
        for month, item in report["monthly"].items():
            a = item["net"]["books"]["signal"]["base"]
            b = item["old"]["books"]["signal"]["base"]
            out.append(
                f"{month}  新模型 {a['tickets']} 笔 / {number(a['net'])} USDT / 回撤 {number(a['drawdown_pct'], '%')}。原基线 {b['tickets']} 笔 / {number(b['net'])} USDT。"
            )
    out.extend(
        [
            "",
            "通过条件要求每月样本充足、两档成本后均盈利并超过同仓位篮子、累计回撤不超 2%、剔除最佳周后仍盈利，同时验证预测误差和方向。",
            "不将补充验证拼入主验证，不改变已冻结的前向模型。",
        ]
    )
    return "\n".join(out) + "\n"


def readable(filename, first, recent):
    with (ROOT / filename).open("x", encoding="utf-8-sig") as fd:
        fd.write(text_report(first, recent))


def train_and_score(p, torch, room, source, receipt, manifest, role, freeze):
    keys = ["legacy-refit", "fit"] if role == "primary" else ["recent_fit"]
    models = {}
    for tag in keys:
        mode = "fit" if tag == "legacy-refit" else tag
        event("gpu_fit_start", model=tag, n=sum(x["n"] for x in receipt["months"].values()))
        digest = train.fit(p, torch, room, source, receipt, mode, legacy=tag == "legacy-refit")
        models[tag] = digest
        event("gpu_fit_complete", model=tag, digest=digest)
    check(safe_inputs(data.plan()) == freeze, "source drift")
    event("holdout_start", role=role, weights=models)
    result = ev.score(p, role, manifest, models)
    check(safe_inputs(data.plan()) == freeze, "source drift")
    event("reconciled", role=role, result=ds.digest(ROOT / role / "result.json"))
    return result


def supplemental(p, torch, room, freeze):
    reader = data.Public(p)
    try:
        event("daily_start", files=96)
        records = daily.fetch(ROOT / "daily", reader)
    finally:
        reader.close()
    check([q["url"] for q in records] == data.source_urls(p, True), "daily period")
    manifest = ds.save(ROOT / "daily.json", records)
    # Verify the whole panel before spending GPU time. No return is scored or used in fitting.
    data.yield_for_desk()
    validated = daily.panel(ROOT / "daily", records)
    check(validated.shape == (17280, 8), "daily dimensions")
    event("daily_complete", manifest=manifest)
    src, rec = data.later_fit(p)
    return train_and_score(p, torch, room, src, rec, manifest, "recent", freeze)


def main():
    p = data.plan()
    freeze = safe_inputs(p)
    check(not (ROOT / "run.json").exists() and not (ROOT / "events.jsonl").exists(), "one run only")
    check(not any((ROOT / "models").iterdir()), "model folder occupied")
    manifest = ds.digest(ROOT / "monthly.json")
    check(
        [i["url"] for i in data.d.load_json(ROOT / "monthly.json")] == data.source_urls(p),
        "monthly inventory",
    )
    started = time.monotonic()
    sealed = ds.save(
        ROOT / "run.json",
        {
            "pid": os.getpid(),
            "start": ds.ms(),
            "protocol": data.LOCK,
            "sources": freeze,
            "archive": manifest,
            "execution": "none",
            "real_funds": False,
        },
    )
    event("started", pid=os.getpid(), sealed=sealed)
    try:
        torch, room = train.prepare_cuda()
        event("cuda_ready", gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__))
        src, rec = data.build_fit(p, manifest)
        first = train_and_score(p, torch, room, src, rec, manifest, "primary", freeze)
        readable("主验证.txt", first, None)
        recent = None
        try:
            recent = supplemental(p, torch, room, freeze)
        except (ValueError, RuntimeError, OSError) as exc:
            event("supplement_blocked", error=type(exc).__name__, message=str(exc)[:165])
        check(safe_inputs(data.plan()) == freeze, "source drift")
        readable("结果.txt", first, recent)
        finish = ds.save(
            ROOT / "result.json",
            {
                "run": sealed,
                "elapsed_s": time.monotonic() - started,
                "finished": ds.ms(),
                "primary": ds.digest(ROOT / "primary/result.json"),
                "gate": first["gate"],
                "recent": ds.digest(ROOT / "recent/result.json") if recent is not None else None,
                "status": "complete" if recent is not None else "supplement_blocked",
                "execution": "none",
                "live": False,
                "promoted": False,
                "profit_verified": False,
            },
        )
        event("finished", result=finish, elapsed_s=round(time.monotonic() - started, 2))
        return 0 if recent is not None else 2
    except Exception as exc:
        event("stopped", error=type(exc).__name__, message=str(exc)[:165])
        raise


if __name__ == "__main__":
    raise SystemExit(main())
