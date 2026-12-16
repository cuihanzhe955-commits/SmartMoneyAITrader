"""Finish one already active, fixed-cutoff Demo observation outside the chat.

The caller hands us an existing Windows process handle by verified birth time.
Only after that writer has gone can a *separate* evidence file be created. Never
restart the desk, arm execution or extend the time window.
"""

import argparse
import ctypes
import http.client
import json
import os
import sqlite3
import time
from collections import Counter
from ctypes import wintypes as win
from datetime import datetime, timedelta, timezone

from scripts import spot_demo_feedback_capture as obs
from scripts.spot_demo_feedback_report import audit, report


def shanghai(t):
    return datetime.fromtimestamp(t / 1000, timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")


def brief(summary):
    meta = summary["capture"]
    obs_stats = summary["all"]
    costs = summary["receipts_independent_of_quotes"]
    stats = obs_stats["models"]

    def err(key):
        n = stats[key]["mae_bp"]
        return "尚无到期样本" if n is None else f"{n:.2f} bp"

    mode = "本次观察已结束" if meta["complete"] else "数据不完整" if meta["ended"] else "阶段快照"
    lines = [
        "Smart Money AI Trader  |  币安现货 Demo",
        mode,
        f"北京时间 {shanghai(meta['begin'])} 至 {shanghai(meta['last'])}",
        f"停止接收新预测 {shanghai(meta['cutoff'])}，随后等待最后约 5 分钟的实际报价。",
        "",
        f"已配对 {summary['counts'].get('started', 0)} 条，已评分 {obs_stats['n']} 条，未结算 {summary['unscored_at_end']} 条。",
        f"用于校准 {summary['counts'].get('updates', 0)} 条，缺少未来报价 {summary['counts'].get('missed', 0)} 条。",
        f"平均绝对误差（越小越好）   原模型 {err('raw')}   校准模型 {err('calibrated')}   价格不变 {err('flat')}",
        f"盘口深度允许估算成本 {obs_stats['executable_depth_n']} 条，其中扣双边费用与滑点预算后为正 {obs_stats['positive_quote_n']} 条。",
        f"预测越过成本线且入场深度足够   原模型 {stats['raw']['signal_n']} 条   校准模型 {stats['calibrated']['signal_n']} 条。",
        "",
        f"观察期间本策略提交的官方模拟委托 {costs['intents']} 笔，已核实成交明细 {costs['matched_trades']} 条，待对账 {costs['pending_reconciliation']} 笔。",
        "盘口表现仅用于评估预测，不能计作账户利润。五分钟模型没有下单权限。",
    ]
    if not stats["calibrated"]["direction_n"] and obs_stats["n"]:
        lines.append("校准模型尚无可比较的非零方向，不能认定其能预测涨跌。")
    if not meta["complete"]:
        lines.append("本文件没有给出完整验收结论。若实验中断，请保留原始记录。")
    return "\n".join(lines) + "\n"


def wait_existing(pid, created, limit):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = (win.DWORD, win.BOOL, win.DWORD)
    k.OpenProcess.restype = win.HANDLE
    k.GetProcessTimes.argtypes = (win.HANDLE,) + (ctypes.POINTER(win.FILETIME),) * 4
    k.WaitForSingleObject.argtypes = (win.HANDLE, win.DWORD)
    k.WaitForSingleObject.restype = win.DWORD
    k.CloseHandle.argtypes = (win.HANDLE,)
    handle = k.OpenProcess(0x1000 | 0x100000, False, pid)
    if not handle:
        raise RuntimeError("no writer")
    try:
        times = [win.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(handle, *(ctypes.byref(x) for x in times)):
            raise RuntimeError("writer identity")
        if ((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime) != created:
            raise RuntimeError("different writer")
        return k.WaitForSingleObject(handle, limit) == 0
    finally:
        k.CloseHandle(handle)


def remainder(path, pid, clock):
    study, _, meta = audit(path, partial=True)
    limit = meta["cutoff"] + obs.fb.HORIZON + obs.fb.GRACE + 30_000
    if meta["ended"] or clock.now() >= limit:
        return path
    if obs.health(obs.BASE, clock.now())[0] != pid:
        return path
    copy = path.with_name("continuation.jsonl")
    counters = Counter()
    errors = 0
    last_refresh = time.monotonic()
    reason = None
    with copy.open("xb") as output, path.open("rb") as old:
        for line in old:
            if not line.endswith(b"\n"):
                break
            item = json.loads(line)
            output.write(line)
            if "frame" in item:
                counters["frames"] += 1
                errors = 0
            elif "gap" in item:
                counters[item["gap"]] += 1
                errors += 1
    with copy.open("a", encoding="utf8", newline="\n") as out:
        while clock.now() < limit and errors < 6:
            if study.stamp >= meta["cutoff"] and not study.pending:
                break
            time.sleep(
                max(0, min(obs.INTERVAL_S, (study.stamp + obs.INTERVAL_S * 1000 - clock.now()) / 1000))
            )
            tick = time.monotonic()
            try:
                if not clock.ready() or tick - last_refresh >= 600:
                    if not clock.refresh():
                        raise obs.Inactive("clock")
                    last_refresh = tick
                frame = obs.frame(clock, obs.BASE, pid, meta["cutoff"])
                issued = study.step(frame)
                obs.put(out, {"frame": frame, "issued": issued})
                counters["frames"] += 1
                errors = 0
            except obs.StopCapture as exc:
                reason = str(exc)
                break
            except (obs.Inactive, OSError, ValueError, sqlite3.Error, http.client.HTTPException) as exc:
                name = type(exc).__name__
                errors += 1
                counters[name] += 1
                obs.put(out, {"gap": name, "at": clock.now()})
                time.sleep(max(0, obs.INTERVAL_S + tick - time.monotonic()))
                continue
            try:
                obs.publish(
                    path.parent.parent, obs.summarize(study, meta["begin"], study.stamp, "collecting")
                )
            except OSError:
                counters["panel_skipped"] += 1
        else:
            reason = "consecutive_gaps" if errors >= 6 else "bounded_end"
        obs.put(
            out,
            {
                "end": {
                    "counts": counters,
                    "learning": study.counts,
                    "pending": len(study.pending),
                    "stopped": reason,
                    "at": clock.now(),
                }
            },
        )
    phase = "interrupted" if reason or study.pending or not study.outcomes else "complete"
    obs.publish(path.parent.parent, obs.summarize(study, meta["begin"], study.stamp, phase))
    return copy


def save(folder, name, body):
    with (folder / name).open("x", encoding="utf-8-sig") as output:
        output.write(body)


def run(args):
    folder = obs.OUT / str(args.start)
    path = folder / "frames.jsonl"
    if folder.is_symlink() or not path.is_file() or path.is_symlink():
        raise RuntimeError("missing source")
    snapshot = report(path, partial=True)
    meta = snapshot["capture"]
    if meta["begin"] != args.start or meta["ended"] or abs(time.time() * 1000 - meta["last"]) > 60000:
        raise RuntimeError("not a current study")
    limit = int(meta["cutoff"] + obs.fb.HORIZON + obs.fb.GRACE + 70_000 - time.time() * 1000)
    if not 0 < limit < 22_000_000:
        raise RuntimeError("deadline")
    status_time = json.loads((obs.BASE / "status.json").read_bytes())["ts"]
    if (
        abs(time.time() * 1000 - status_time) > 30_000
        or obs.health(obs.BASE, max(status_time, meta["last"]))[0] != args.desk
    ):
        raise RuntimeError("desk changed")
    save(folder, "阶段快照.txt", brief(snapshot))
    with (folder / "local-finish.jsonl").open("x", encoding="utf8") as proof:
        obs.put(
            proof, {"state": "local", "pid": os.getpid(), "cutoff": meta["cutoff"], "checked": meta["last"]}
        )
        ended = wait_existing(args.writer, args.birth, limit)
        if ended:
            _, _, latest = audit(path, partial=True)
            if not latest["ended"] and time.time() * 1000 - latest["last"] < 50_000:
                clk = obs.ExchangeTime()
                if clk.refresh():
                    try:
                        path = remainder(path, args.desk, clk)
                    except obs.StopCapture:
                        pass
        final = report(path, partial=True)
        save(folder, "复核统计.json", json.dumps(final, indent=2, ensure_ascii=False, allow_nan=False))
        save(folder, "本轮结果.txt", brief(final))
        obs.put(proof, {"state": "done", "full": final["capture"]["complete"], "source": path.name})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="一次性本地收尾，延续当前模拟观察，不延长截止时间")
    for name in ("start", "desk", "writer", "birth"):
        parser.add_argument(name, type=int)
    params = parser.parse_args()
    try:
        run(params)
    except (RuntimeError, OSError, ValueError, sqlite3.Error, ArithmeticError, KeyError, TypeError) as exc:
        folder = obs.OUT / str(params.start)
        if folder.is_dir() and not folder.is_symlink():
            save(
                folder,
                "收尾检查中断.txt",
                "未能独立完成本轮核对。保留已写入记录，不能认定实验通过。\n" + type(exc).__name__,
            )
        raise SystemExit(1) from None
