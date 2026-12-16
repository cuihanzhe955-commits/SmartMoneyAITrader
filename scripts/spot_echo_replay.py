"""Offline recovery for the locked choice experiment. Raw intake failure stays recorded."""

from __future__ import annotations

import sys
from pathlib import Path

from scripts import spot_choice_eval as ev
from scripts import spot_choice_fit as fit
from scripts import spot_choice_report as report
from scripts import spot_echo_panel as data
from scripts import spot_model_store as store
from scripts.spot_model_store import require as check

ROOT = data.ROOT
CODE = ("spot_minute_echo", "spot_echo_panel", "spot_echo_replay")


def recovery_plan():
    return {
        "source": store.digest(fit.ROOT / "protocol.json"),
        "model": store.digest(fit.OUT / "model.json"),
        "source_failure": store.digest(
            fit.ROOT / "runs/20261216T115734-55156/monthly-history-end.json"
        ),
        "code": {
            f"scripts/{name}.py": store.digest(Path(f"scripts/{name}.py"))
            for name in CODE
        },
        "rule": "Only the 54 byte-identical VIRTUAL repeats on 2026-07-16. All six targets, full months.",
        "day_zip": data.DAY_PIN,
        "execution": "none",
        "promotion": False,
    }


def evaluate(group, p, spec):
    """Use the sealed predictor, schedule, review policy, independent ledger and screens."""
    torch = fit.train.prepare()
    _, exit_spec, _ = fit.parent()
    _, adapt, _ = fit.prior.parent()
    _, quality, _ = fit.adapt.parent()
    _, relay = fit.relay.validated()
    check(
        quality["data"] == adapt["data"] == relay["data"] == spec["data"]
        and exit_spec["data"]["norm"] == relay["data"]["norm"],
        "normalization drift",
    )
    state = ev.old.previous.prior.build(torch, relay)
    origin = fit.quality.nets(torch, quality)
    scaled = fit.adapt.nets(torch, adapt)
    previous_exit = fit.prior.nets(torch, exit_spec)
    fresh = fit.nets(torch, spec)

    def extra(x):
        controls = ev.policy.previous.old
        base = controls.fields(
            controls.fixed.outputs(torch, origin, x),
            controls.fixed.outputs(torch, scaled, x),
            quality["cuts_bp"],
        )
        return base | ev.policy.fields(fit.predict(torch, fresh, x))

    assets = p["groups"][group]
    local = dict(p, assets=assets, targets=[s for s in assets if s in p["targets"]])
    reviews = ev.old.Reviews(local, torch, previous_exit, state[-1])
    view = data.Panel(p, group, reviews)
    normal, aux = ev.panel.load(local, view, torch, state, extra)
    return ev.score_panel(local, normal, aux, reviews)


def save_group(group, p, spec, weights):
    check(group in ("A", "B"), "unexpected cohort")
    outputs = evaluate(group, p, spec)
    for (result, logs, trace, values, reviews), kind in zip(
        outputs, ("result", "boundary"), strict=True
    ):
        prefix = group + "-" + kind + "-"
        for part, items in (("tickets", logs), ("choices", trace)):
            path = ROOT / (prefix + part + ".jsonl")
            store.publish_file(
                path, data=ev.old.previous.prior.old.old.journal_bytes(items)
            )
            result[part + "_sha"] = store.digest(path)
        for part, items in (("forecast", values), ("review", reviews)):
            path = ROOT / (prefix + part + "s.npz")
            result[part + "_sha"] = fit.previous.base.export.publish_npz(path, items)
        result.update(
            model=weights["model"],
            parent=weights["receipt"],
            plan=store.digest(fit.ROOT / "protocol.json"),
            archive=store.digest(ROOT / (group + "-inventory.json")),
            recovery=store.digest(ROOT / "recovery.json"),
            group=group,
        )
        path = ROOT / (group + "-" + kind + ".json")
        store.publish_file(path, data=store.encode(result))
        check(store.encode(fit.read(path)) == store.encode(result), "report drift")
    print("reconciled", group, flush=True)


def collect(p, spec, weights):
    summary, receipts = {}, {}
    files = [
        ROOT / "recovery.json",
        fit.ROOT / "replicas.json",
        ROOT / "derived" / data.NAME,
        fit.ROOT / "audit" / data.DAILY,
        fit.ROOT / "audit" / (data.DAILY + ".CHECKSUM"),
        fit.ROOT / "runs/20261216T115734-55156/monthly-history-end.json",
        *map(Path, recovery_plan()["code"]),
        Path("tests/test_spot_minute_echo.py"),
    ]
    for path in data.ar.sources(p).values():
        if path.parent == fit.ROOT / "public":
            files += [path, data.ar.arch._sidecar(path).relative_to(Path.cwd())]
    check(len(files) == 346, "unexpected backup inventory")
    for group in ("A", "B"):
        data.Panel(p, group, None)
        inventory = ROOT / (group + "-inventory.json")
        files.append(inventory)
        pair = []
        receipts[group] = {}
        for kind in ("result", "boundary"):
            path = ROOT / (group + "-" + kind + ".json")
            obj = fit.read(path)
            check(
                obj["group"] == group
                and obj["model"] == weights["model"]
                and obj["archive"] == store.digest(inventory)
                and obj["recovery"] == store.digest(ROOT / "recovery.json")
                and obj["plan"] == store.digest(fit.ROOT / "protocol.json"),
                "group identity",
            )
            files.append(path)
            receipts[group][kind] = store.digest(path)
            for part, suffix in (
                ("forecast", "s.npz"),
                ("review", "s.npz"),
                ("tickets", ".jsonl"),
                ("choices", ".jsonl"),
            ):
                extra = ROOT / (group + "-" + kind + "-" + part + suffix)
                check(
                    obj[part + "_sha"] == store.digest(extra), "group ledger integrity"
                )
                files.append(extra)
            pair.append(obj)
        summary[group] = pair
    for kind in ("result", "boundary"):
        path = ROOT / (kind + ".json")
        store.publish_file(
            path,
            data=store.encode(
                {
                    "groups": {g: items[kind] for g, items in receipts.items()},
                    "execution": "none",
                    "promotion": False,
                    "screen_passed": all(
                        m["screen_passed"] for m, _ in summary.values()
                    )
                    if kind == "result"
                    else None,
                }
            ),
        )
        files.append(path)
    report_path = ROOT / "REPORT.md"
    note = (
        "\n\n## 归档异常与只读复验\n\n原始下载校验未通过，失败记录保留。"
        "2026-07-16 UTC 的 VIRTUALUSDT 月档与日档均重复 00:00 至 00:53。"
        "每条重复行与原行逐字节相同，日档与月档对应部分完全相同。"
        "两个文件来自同一发布方，不能视为两个独立行情源。"
        "在单独副本仅移除这 54 条，保留 44,640 个连续分钟。"
        "未填补缺价、未改变币种、日期、模型、交易规则或成本。"
        "两个读取器分别验证价格和时间，原始档与修复档分开保存。详见 recovery.json 和 A-inventory.json。\n"
    )
    store.publish_file(
        report_path, data=report.render(p, spec, summary) + note.encode("utf8")
    )
    check(
        fit.validated()[0] == p and recovery_plan() == fit.read(ROOT / "recovery.json"),
        "study drift",
    )
    receipt = fit.extend(
        weights["receipt"], "choice16-replay", "choice16-weights", files + [report_path]
    )
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "result": store.digest(ROOT / "result.json"),
                "boundary": store.digest(ROOT / "boundary.json"),
                "report": store.digest(report_path),
                "receipt": receipt,
                "groups": receipts,
                "verified": True,
                "execution": "none",
                "promotion": False,
                "derived_input": True,
                "recovery": store.digest(ROOT / "recovery.json"),
            }
        ),
    )
    print("both groups and backup copies verified", receipt, flush=True)


def run(action):
    check(action in ("A", "B", "collect"), "only two groups and collection")
    p, spec = fit.validated()
    weights = fit.read(fit.ROOT / "replicas.json")
    check(weights["model"] == store.digest(fit.OUT / "model.json"), "unbacked weights")
    store.publish_file(ROOT / "recovery.json", data=store.encode(recovery_plan()))
    with store.exclusive(ROOT / (action + ".lock")):
        if action == "collect":
            collect(p, spec, weights)
        else:
            save_group(action, p, spec, weights)


if __name__ == "__main__":
    from scripts.spot_train_scratch import _offline, _worker

    _worker(False)
    sys.addaudithook(_offline)
    run(sys.argv[1])
