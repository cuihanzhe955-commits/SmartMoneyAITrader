"""One off-grid public shadow observation before lights-out. Separate from the frozen UTC run."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

from scripts import spot_amplitude_forward as fwd

CN = timezone(timedelta(hours=8))
STAMP = int(datetime(2026, 12, 14, 18, tzinfo=CN).timestamp()) * 1000
OUT = fwd.d.ROOT / "evening-20261214"
M = fwd.M
check = fwd.ds.check


def sync(clock, event, pause, deadline):
    if fwd.refresh(clock, event):
        return True
    # Never retry a rejected source, a disagreement, or a failed certificate check.
    if not getattr(clock, "interrupted", False) or clock.now() + 15000 >= deadline:
        return False
    pause(3)
    return fwd.refresh(clock, event)


def observe(out, clock, stamp, bundle, event, read, pause):
    result = {
        "decision": stamp,
        "entry": stamp + M,
        "end": stamp + fwd.PERIOD + M,
        "status": "incomplete",
        "issued": 0,
        "closed": 0,
        "results": None,
        "execution": "none",
        "profit_verified": False,
        "independent_of_core": False,
        "scope": "one supplementary time group, overlapping the 20:00 observation",
    }

    def guarded(assets, cutoff, count, *, now_ms):
        limit = stamp + M - 5000 if cutoff == stamp else result["end"] + 7 * M
        return fwd.retry_read(
            assets,
            cutoff,
            count,
            now_ms=now_ms,
            clock=clock,
            deadline=limit,
            event=event,
            read=read,
            pause=pause,
        )

    try:
        check(type(stamp) is int and stamp % M == 0 and clock.now() < stamp + M - 5000, "missed decision")
        fwd.wait_until(clock, stamp - 90000, pause)
        check(sync(clock, event, pause, stamp + M - 5000), "no decision clock")
        fwd.wait_until(clock, stamp + 2500, pause)
        sealed = fwd.forecast(out, clock, stamp, bundle, guarded, event)
        result.update(issued=1, prediction=sealed[0], sealed_at=sealed[1])
        fwd.wait_until(clock, result["end"] - 90000, pause)
        check(sync(clock, event, pause, result["end"] + 7 * M), "no exit clock")
        fwd.wait_until(clock, result["end"] + 3000, pause)
        batch = fwd.settle(out, clock, stamp, sealed, bundle, guarded, event)
        result.update(
            status="complete",
            closed=1,
            scored_cases=len(fwd.d.ASSETS),
            results=fwd.metrics.summarise(*batch),
        )
    except fwd.candles.PublicRefused as exc:
        event("venue_refused", status=exc.status)
        result.update(status="refused", http_status=exc.status)
    except (ValueError, RuntimeError, TimeoutError) as exc:
        error = "no_outcome" if result["issued"] else "no_prediction"
        result.update(gap=error, kind=type(exc).__name__)
        event(error, kind=type(exc).__name__)
    return result


def summary(result):
    lines = [
        "Smart Money AI Trader · 今晚的 4 小时补充观察",
        "北京时间 12 月 14 日 18:00 预测，18:01 至 22:01 计价。",
        "仅公开现货价格，无账户委托。与原实验重叠，不并入原统计。",
    ]
    if result["status"] != "complete":
        lines.append("观察未完成，请核对 events.jsonl。未补造缺失的预测或价格。")
        return "\n".join(lines)
    lines.extend(["已完成一次观察，8 个币种。单组结果不能验证盈利能力。", ""])
    for key, label in (("old", "原模型"), ("new_raw", "新模型未校准"), ("new", "新模型校准后")):
        row = result["results"][key]
        book = row["books"]["signal"]["base"]
        stats = row["all"]
        lines.append(
            f"{label}  平均预测 {stats['forecast_bp'] / 100:+.3f}%  "
            f"平均实际 {stats['actual_bp'] / 100:+.3f}%  平均绝对误差 {stats['mae_bp'] / 100:.3f} 个百分点"
        )
        if book["tickets"]:
            lines.append(
                f"模拟入场 {book['tickets']} 次，扣成本净额 {book['net']:+.4f} USDT，"
                f"最大回撤 {book['drawdown_pct']:.3f}%。"
            )
        else:
            lines.append("未触发模拟入场，无法评价交易收益与回撤。")
    lines.append("每组本金 400 USDT，每币 25 USDT，单边手续费 0.10%，滑点 0.15%。")
    return "\n".join(lines)


def main():
    check(not OUT.exists() and not OUT.is_symlink(), "observation folder already exists")
    core = fwd.OUTPUT / "run.json"
    prior = fwd.d.load_json(core)
    provenance = fwd.checked_history()
    check(
        prior["freeze"] == provenance
        and prior["exchange_execution"] is False
        and prior["grid"][0] == STAMP + 2 * 60 * M,
        "core observation changed",
    )
    bundle = fwd.model.load()
    clock = fwd.PublicClock()
    check(sync(clock, lambda *_a, **_kw: None, time.sleep, STAMP), "public clock not verified")
    check(fwd.verified(clock) < STAMP - M, "too late to register observation")
    cutoff = (fwd.verified(clock) - 5000) // M * M
    panel = fwd.retry_read(
        fwd.d.ASSETS,
        cutoff,
        fwd.WARMUP,
        now_ms=fwd.verified(clock),
        clock=clock,
        deadline=min(clock.now() + 55000, STAMP - M),
        event=lambda *_a, **_kw: None,
        read=fwd.candles.read_panel,
        pause=time.sleep,
    )
    fwd.loaded(bundle, panel)
    started = fwd.verified(clock)
    check(started < STAMP - M, "missed preregistration")
    plan = {
        "pid": os.getpid(),
        "grid": [STAMP],
        "start": started,
        "expected_exit": STAMP + fwd.PERIOD + M,
        "assets": list(fwd.d.ASSETS),
        "clock": clock.snapshot(),
        "freeze": provenance,
        "core_plan": fwd.ds.digest(core),
        "observer": fwd.ds.digest(__file__),
        "preflight": {"end": cutoff, "bars": int(panel.size)},
        "exchange_execution": False,
        "core_overlap_minutes": 120,
        "included_in_core_statistics": False,
    }
    OUT.mkdir(exist_ok=False)
    with (OUT / "events.jsonl").open("xb") as journal:
        event = fwd.event_writer(journal)
        event("ready", plan=fwd.ds.save(OUT / "run.json", plan))
        try:
            result = observe(OUT, clock, STAMP, bundle, event, fwd.candles.read_panel, time.sleep)
            check(
                fwd.checked_history() == provenance
                and fwd.ds.digest(core) == plan["core_plan"]
                and fwd.ds.digest(__file__) == plan["observer"],
                "frozen inputs changed",
            )
            result.update(finished=fwd.ds.ms(), freeze=provenance)
            digest = fwd.ds.save(OUT / "result.json", result)
            with (OUT / "今晚结果.txt").open("x", encoding="utf-8-sig") as f:
                f.write(summary(result) + "\n")
            event("finished", status=result["status"], result=digest)
            return 0 if result["status"] == "complete" else 2
        except Exception as exc:
            event("stopped", kind=type(exc).__name__)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
