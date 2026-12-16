"""Isolated daily scoring worker. Reuses model code but never reads any account or pilot.

Runs with a socket audit guard in its own process. The hand-off is a frozen day
of strictly closed spot bars. Fills, active quotes and account balances are NOT labels.
"""

from datetime import date
from itertools import chain
import json
import math

from scripts.research_weekly_spot import parse_bar
from scripts.spot_demo_market import BASE, SYMBOLS, ANCHOR, DAY, archived, millis, utc_day
from scripts.weekly_budget_data import Candle
from scripts.weekly_learning_cycle import offline, history, capacity, trial, engine, validate
from scripts.weekly_learning_data import COUNT, LOCK, ROOT, D0, WEEK, development, protocol, Panel, mature
from scripts.weekly_learning_feedback import issue, rules, observations, realized, errors, HEADS
from scripts.weekly_learning_policy import forecast
from scripts.weekly_learning_store import Journal, digest, encode, exclusive, publish

BRANCH = BASE / "learner"
FIRST = D0 + COUNT * WEEK
PARENT = "a5aae08d717c433cca34395279afede5dea84295390a530b03c4851e3559ee5f"
SCOPE = "binance-public-spot-daily-research/v1"


def ensure(ok, reason):
    if not ok:
        raise ValueError(reason)


def seal(path, record):
    raw = encode(record)
    if path.exists():
        ensure(path.read_bytes() == raw, "历史预测或纠偏记录已变化")
    else:
        publish(path, raw)
    return digest(raw)


def inputs(until):
    base = development()
    ensure(base.end == ANCHOR and set(base.tape) == set(SYMBOLS), "离线基础行情不匹配")
    tape = {sym: dict(table) for sym, table in base.tape.items()}
    lineage = {ANCHOR: protocol()["data_sha"]}
    for d, rows, sha in archived(through=until):
        for symbol, row in rows.items():
            end, bar = parse_bar(row)
            ensure(end == d + DAY and end not in tape[symbol], "实时日档日期不匹配")
            tape[symbol][end] = Candle(bar.high, bar.low, bar.close, bar.quote, bar.trades, float(row[1]))
        lineage[d + DAY] = sha
    ensure(until in lineage, "收盘日档未更新")
    return Panel(tape, base.groups), lineage


def sunday(day):
    return day - ((day.weekday() + 1) % 7) * DAY


def extend(panel, lineage, primary, spec, device, branch):
    journal = Journal(branch / "weekly", LOCK)
    fp = engine()
    with journal.writer() as store:
        for i, (_, pack) in enumerate(store.verified()):
            d = FIRST + i * WEEK
            ensure(
                d <= panel.end and pack["origin"] == primary.latest and pack["branch"] == SCOPE,
                "模型日期或分支错误",
            )
            validate(pack, d, lineage[max(ANCHOR, d - 2 * DAY)], fp)
        added = 0
        while (d := FIRST + len(store.versions) * WEEK) <= panel.end:
            src = lineage[max(ANCHOR, d - 2 * DAY)]
            use, room = capacity(device, lambda: False, lambda _: None)
            pack, info = trial(panel, d, spec, store.latest, use, src, fp)
            pack.update(branch=SCOPE, origin=primary.latest)
            info["capacity"] = room
            validate(pack, d, src, fp)
            store.record(pack, info)
            added += 1
    return journal, added


def daily(panel, journal, weekly, source, day):
    """A daily re-score is informational; it is not a newly fitted weekly weight file."""
    key = journal.latest
    model = journal.load(key)
    ensure(model["decision"] == str(sunday(day)) and day == panel.end, "模型或收盘日线已过期")
    ensure(weekly["key"] == key and weekly["decision"] == model["decision"], "纠偏模型错位")
    forecasts = forecast(panel, model, day)
    values = observations(dict(model=model["model"], forecasts=forecasts))
    for h, rows in values.items():
        w = weekly["policy"][h]["weight"]
        for row in rows.values():
            row.append(row[1] + w * (row[0] - row[1]))
    targets, half, reasons = {}, {}, {}
    for group, row in zip(panel.groups, forecasts, strict=True):
        ensure(row["cutoff"] == str(day - 2 * DAY), "预测特征截止日错误")
        for symbol in group:
            # Equal weight of the four 10k sleeves on a single 10k account.
            targets[symbol] = row["targets"]["ai"][symbol] / len(panel.groups)
            half[symbol] = row["targets"]["half"][symbol] / len(panel.groups)
            reasons[symbol] = row["reason"] if symbol in row["heads"] else "inactive"
    return dict(
        scope=SCOPE,
        decision=str(day),
        weekly=model["decision"],
        model=key,
        source=source,
        cutoff=str(day - 2 * DAY),
        outcome=str(mature(day)),
        device=journal.versions[key]["telemetry"]["device"],
        gate=model["calibration"]["reason"],
        targets=targets,
        half=half,
        reasons=reasons,
        values=values,
        correction=weekly["policy"],
        released=False,
    )


def verify_signal(record, today):
    ensure(
        record["scope"] == SCOPE
        and record["released"] is False
        and record["decision"] == str(today)
        and record["weekly"] == str(sunday(today))
        and record["cutoff"] == str(today - 2 * DAY)
        and record["outcome"] == str(mature(today)),
        "今日模型尚未核验",
    )
    for name in ("targets", "half", "reasons"):
        ensure(set(record[name]) == set(SYMBOLS), "预测币种不完整")
    targets, half = record["targets"], record["half"]
    for s in SYMBOLS:
        ensure(
            type(targets[s]) in (int, float)
            and type(half[s]) in (int, float)
            and half[s] in (0.0, 50.0)
            and targets[s] in ((25.0, 50.0, 75.0) if half[s] else (0.0,)),
            "目标仓位无效",
        )
    ensure(sum(targets.values()) == sum(half.values()) <= 800, "持仓预算不匹配")
    eligible = {s for s in SYMBOLS if half[s]}
    for h in HEADS:
        preds = record["values"][h]
        ensure(set(preds) == eligible if h in HEADS[:2] else set(preds) <= eligible, "预测资格不符")
        for row in preds.values():
            ensure(
                len(row) == 3 and all(type(x) in (int, float) and math.isfinite(x) for x in row),
                "非有限预测",
            )
    return record


def settle(folder, panel):
    scores = folder / "realized"
    scores.mkdir(exist_ok=True)
    seen = set()
    for path in sorted((folder / "forecasts").glob("*.json")):
        raw = path.read_bytes()
        obj = json.loads(raw)
        d = date.fromisoformat(obj["decision"])
        ensure(
            path.name == f"{d}_{digest(raw)}.json" and d not in seen and d <= panel.end,
            "滚动预测文件重复或已改变",
        )
        seen.add(d)
        verify_signal(obj, d)
        if mature(d) <= panel.end:
            y = realized(panel, obj, panel.end)
            report = dict(
                key=digest(raw),
                decision=str(d),
                available=str(mature(d)),
                values=y,
                error={h: errors(obj, y, h) for h in HEADS},
            )
            seal(scores / path.name, report)
        else:
            ensure(not (scores / path.name).exists(), "不允许提前评分")
    expected = {d for d in seen if mature(d) <= panel.end}
    ensure(len(list(scores.glob("*.json"))) == len(expected), "存在无法配对的评分")
    return len(expected)


def load_signal(d, folder=BRANCH):
    paths = list((folder / "forecasts").glob(f"{d}_*.json"))
    ensure(len(paths) == 1, "缺少唯一的当日预测")
    raw = paths[0].read_bytes()
    ensure(paths[0].name == f"{d}_{digest(raw)}.json", "预测文件校验失败")
    return verify_signal(json.loads(raw), d), digest(raw)


def run(day, device="auto"):
    ensure(day == utc_day(millis()), "只允许当前 UTC 日期")
    spec = protocol()
    with exclusive(BRANCH):
        primary = Journal(ROOT / "versions", LOCK)
        ensure(len(primary.versions) == COUNT and primary.latest == PARENT, "研究基准版本不一致")
        panel, lineage = inputs(day)
        journal, added = extend(panel, lineage, primary, spec, device, BRANCH)
        carry, path = None, BRANCH / "feedback"
        path.mkdir(exist_ok=True)
        for item in issue(chain(history(primary, spec), journal.verified()), panel, rules()):
            if item["decision"] >= str(FIRST):
                seal(path / (item["decision"] + ".json"), item)
                carry = item
        signal = verify_signal(daily(panel, journal, carry, lineage[day], day), day)
        ensure(utc_day(millis()) == day, "日期已切换，请重新核验")
        path = BRANCH / "forecasts"
        path.mkdir(exist_ok=True)
        key = digest(encode(signal))
        ensure(
            not any(p.name != f"{day}_{key}.json" for p in path.glob(f"{day}_*.json")), "拒绝改写已有预测"
        )
        seal(path / f"{day}_{key}.json", signal)
        scored = settle(BRANCH, panel)
        return dict(
            day=str(day),
            cutoff=signal["cutoff"],
            weekly=signal["weekly"],
            key=key,
            device=signal["device"],
            added=added,
            trained=len(journal.versions),
            reviewed=scored,
            eligible=sum(bool(x) for x in signal["targets"].values()),
            capital=sum(signal["targets"].values()),
            risk=signal["gate"],
        )


if __name__ == "__main__":
    offline()
    print(json.dumps(run(utc_day(millis())), allow_nan=False))
