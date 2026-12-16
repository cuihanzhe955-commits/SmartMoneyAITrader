"""One-shot read-only postprocessor for a particular sealed run. No polling, trading or network."""

from __future__ import annotations

import calendar
import json
import os
import re
import sys
from datetime import UTC, datetime
from functools import lru_cache
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from scripts import spot_model_store as store
from scripts import spot_stress_readout as audit
from scripts.spot_model_store import require as check

ROOT = Path("artifacts/dec16-factor-v1")
PROTOCOL = "03f552d69e5f4d84f9eda1df7b3cf3c6c3d63063fc8801c3911ee4ee09046b35"
MODEL = "1723871f6bac37a4fc71375b5dbb2e452fccf7aa032b445e2bb13e0b25fe9420"
STAGES = ("train", "monthly-history", "monthly-verification")


def read(path, expected=None):
    raw = store.safe_path(path).read_bytes()
    check(
        expected is None or store.sha(raw) == expected,
        "mismatched receipt: " + path.name,
    )
    return json.loads(raw)


def check_stage(run, stage):
    proof = read(run / (stage + "-end.json"))
    start = read(run / (stage + "-start.json"))
    check(
        proof["stage"] == stage
        and all(proof[k] == v for k, v in start.items())
        and proof["controller"] == int(run.name.split("-")[-1])
        and proof["execution"] == "none"
        and proof["promotion"] is False
        and proof["network"] == (stage == "monthly-history")
        and proof["exit_code"] == 0
        and proof["scratch_removed"]
        and proof["log_sha256"] == store.digest(run / (stage + ".log")),
        "stage not verified: " + stage,
    )
    return proof


def training(root, run):
    p = read(root / "protocol.json", PROTOCOL)
    check(
        p["costs"] == audit.COSTS and not any(p["permissions"].values()),
        "unexpected contract",
    )
    check(
        read(root / "sealed.json") == {"model": MODEL, "protocol": PROTOCOL}
        and read(root / "replicas.json")["model"] == MODEL,
        "unsealed weights",
    )
    model = read(root / "models/model.json", MODEL)
    check(
        model["protocol"] == PROTOCOL
        and not model["promotion"]
        and model["execution"] == "none",
        "weights not offline",
    )
    check(
        [m["seed"] for m in model["members"]] == p["seeds"], "training members differ"
    )
    proof = check_stage(run, "train")
    totals = audit.device_counts(
        model["members"], epochs=p["epochs"], stride=p["save_every"]
    )
    per = (model["data"]["rows"]["fit"] + p["batch"] - 1) // p["batch"]
    logs = (run / "train.log").read_text("utf8").splitlines()
    for m in model["members"]:
        check(
            m["file"] == f"factor-{m['seed']}.npz"
            and store.digest(store.safe_path(root / "models" / m["file"]))
            == m["sha256"],
            "weight hash mismatch",
        )
        checkpoints = [
            line.split() for line in logs if line.startswith("saved " + m["job"] + " ")
        ]
        check(len(checkpoints) == len(m["devices"]), "missing saved blocks")
        for fields, device in zip(checkpoints, m["devices"], strict=True):
            check(fields[3] == device, "device log differs from model")
        check(
            sum(m["steps"].values()) == per * p["epochs"] == int(checkpoints[-1][2]),
            "incomplete member",
        )
    return p, {
        "steps": totals,
        "seconds": proof["elapsed_seconds"],
        "drive": proof["drive"],
        "completed": proof["finished"],
        "model": MODEL,
    }


def market_reader(root, p, corrections):
    pins = read(root / "source-checksums.json", p["checksums"])

    @lru_cache(maxsize=10)
    def month(asset, stamp):
        check(
            asset in p["targets"] and stamp in p["months"], "outside the sealed roster"
        )
        name = f"{asset}-1m-{stamp}.zip"
        url = (
            "https://data.binance.vision/data/spot/monthly/klines/"
            + asset
            + "/1m/"
            + name
        )
        digest = pins[asset][url]
        source = store.safe_path(root / "public" / name)
        check(store.digest(source) == digest, "source digest mismatch")
        if name in corrections:
            source = store.safe_path(corrections[name][0])
            check(store.digest(source) == corrections[name][1], "derived price drift")
        y, m = map(int, stamp.split("-"))
        left = int(datetime(y, m, 1, tzinfo=UTC).timestamp()) * 1000
        prices = []
        with ZipFile(source) as archive:
            entries = archive.infolist()
            check(
                len(entries) == 1
                and entries[0].filename == name[:-4] + ".csv"
                and 0 < entries[0].file_size < 18_000_000,
                "invalid minute source",
            )
            with archive.open(entries[0]) as stream:
                for i, line in enumerate(stream):
                    row = line.split(b",")
                    t = (left + i * audit.MINUTE) * 1000
                    check(
                        len(row) == 12
                        and int(row[0]) == t
                        and int(row[6]) == t + 59999999,
                        "missing, repeated or misaligned minute",
                    )
                    value = float(row[4])
                    check(isfinite(value) and value > 0, "invalid price")
                    prices.append(value)
        check(
            len(prices) == calendar.monthrange(y, m)[1] * 1440, "month length mismatch"
        )
        return left, prices

    def lookup(asset, t):
        left, prices = month(
            asset, datetime.fromtimestamp(t / 1000, UTC).strftime("%Y-%m")
        )
        i = (t - left) // audit.MINUTE
        return prices[i : i + 721]

    return lookup


def review(root, prices, group, kind, record, arms=audit.ARMS):
    label = f"{group}-{kind}"
    file = store.safe_path(root / (label + "-tickets.jsonl"))
    check(store.digest(file) == record["tickets_sha"], "ticket hash mismatch")
    tickets = [json.loads(line) for line in file.read_bytes().splitlines()]
    compare = {}
    for arm in arms:
        rows = {level: [] for level in audit.LEVELS}
        for t in tickets:
            if t["arm"] != arm:
                continue
            check(
                t["level"] in rows
                and t["index"] in (0, 1, 3, 5, 6, 7)
                and record["assets"][t["index"]] == t["asset"],
                "wrong trade identifier",
            )
            rows[t["level"]].append(t)
        compare[arm] = audit.verify_pair(record["books"][arm], rows, prices)
    return compare


def evaluate(root, run):
    p, stats = training(root, run)
    for stage in STAGES[1:]:
        check_stage(run, stage)
    end = read(run / "complete.json")
    verified = read(root / "verified.json", end["primary"])
    check(
        end["execution"] == verified["execution"] == "none"
        and end["promotion"] is False
        and verified["promotion"] is False
        and verified["verified"] is True
        and verified["boundary"] == end["boundary"]
        and store.digest(root / "REPORT.md") == verified["report"],
        "unverified output",
    )
    archive = store.digest(root / "archives.json")
    manifest = read(root / "archives.json", archive)
    check(
        manifest["binding"]["model"] == MODEL
        and manifest["binding"]["protocol"] == PROTOCOL
        and len(manifest["files"]) == 196,
        "wrong intake",
    )
    corrections = {}
    for row in manifest["files"]:
        if "echo" in row:
            name = row["url"].split("/")[-1]
            corrections[name] = (root / "derived" / name, row["echo"]["derived"])
    prices = market_reader(root, p, corrections)
    results = {}
    gates = {}
    for kind in ("result", "boundary"):
        summary = read(root / (kind + ".json"), verified[kind])
        check(
            set(summary["groups"]) == {"A", "B"}
            and summary["execution"] == "none"
            and not summary["promotion"],
            "summary incomplete",
        )
        for group, digest in summary["groups"].items():
            label = f"{group}-{kind}"
            rec = read(root / (label + ".json"), digest)
            check(
                verified["groups"][group][kind] == digest
                and rec["assets"] == p["groups"][group]
                and rec["group"] == group
                and rec["model"] == MODEL
                and rec["plan"] == PROTOCOL
                and rec["archive"] == archive
                and rec["execution"] == "none"
                and not rec["promotion"]
                and rec["primary"] == "factor"
                and rec["decisions"] == (2248 if kind == "result" else 208),
                "group mismatch",
            )
            results[label] = review(root, prices, group, kind, rec)
            if kind == "result":
                check(
                    rec["screen_passed"] == (not rec["failed"]), "acceptance flag drift"
                )
                gates[group] = rec["screen_passed"]
        if kind == "result":
            check(
                summary["screen_passed"] == all(gates.values()), "group gate mismatch"
            )
    return {
        "run": run.name,
        "verified_receipt": end["primary"],
        "training": stats,
        "results": results,
        "screen_passed": all(gates.values()),
        "execution": "none",
        "promotion": False,
    }


def render(summary):
    s = summary["training"]["steps"]
    lines = [
        "# 12 小时现货回测 · 成本与最佳周复核",
        "",
        f"训练实际完成 CUDA {s['cuda']} 步，CPU {s['cpu']} 步。独立复算每分钟清仓净值、成本与交易周。",
        "两组通过原研究筛选，仍需独立复验。"
        if summary["screen_passed"]
        else "未通过原研究盈利验收。",
        "每组每方案初始 400 USDT，常规每笔 25。单边手续费 0.10%，滑点从 0.15% 加倍到 0.30%。压力档固定成交数量、时间和标的。表中金额为 USDT。",
    ]
    labels = {
        "spread": "原混合模型",
        "choice": "现金模型",
        "factor": "大盘与单币分开预测",
    }

    def val(n):
        return "样本不足" if n is None else f"{n:+.4f}"

    for kind, title in (("result", "主样本"), ("boundary", "月初补充，单独统计")):
        lines += [
            "",
            f"## {title}",
            "",
            "|组别|方案|成交|活跃周|净额|回撤|去最佳周|双倍滑点净额|双倍回撤|双倍减原最佳周|双倍减压力最佳周|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group in ("A", "B"):
            for key, label in labels.items():
                r = summary["results"][group + "-" + kind][key]
                base, stress, h = r["base"], r["stress"], r["exclusions"]
                lines.append(
                    f"|{group}|{label}|{base['tickets']}|{len(base['weekly'])}|{val(base['net'])}|{base['drawdown_pct']:.4f}%|{val(h['base_ex'])}|{val(stress['net'])}|{stress['drawdown_pct']:.4f}%|{val(h['same_week_ex'])}|{val(h['stress_ex'])}|"
                )
    lines += [
        "",
        "按 UTC 入场周划分，先固定常规成本下的最佳周再复算，同时列出按压力档重新排序的结果。均不补单。少于两个活跃周不判定剔除后盈利。单项正收益不等于通过全部验收，未改动运行中的模型和资金权限。",
    ]
    return "\n".join(lines) + "\n"


def wait_for_exit(pid, started):
    """Block on only the existing controller, with no periodic polling or scheduled task."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    op = kernel.OpenProcess
    op.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    op.restype = wintypes.HANDLE
    handle = op(0x100000 | 0x1000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())

    def bind(name, parameters, ret=wintypes.BOOL):
        fn = getattr(kernel, name)
        fn.argtypes = parameters
        fn.restype = ret
        return fn

    close = bind("CloseHandle", [wintypes.HANDLE])
    try:
        ft = ctypes.c_ulonglong
        clocks = [ft() for _ in range(4)]
        gettime = bind("GetProcessTimes", [wintypes.HANDLE] + [ctypes.POINTER(ft)] * 4)
        check(
            gettime(handle, *[ctypes.byref(v) for v in clocks]),
            "could not identify controller",
        )
        created = clocks[0].value / 1e7 - 11644473600
        check(-1 <= started - created < 60, "controller ID reused")
        print("bound to original controller", pid, flush=True)
        wait = bind(
            "WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD
        )
        check(wait(handle, 7200000) == 0, "controller unavailable or deadline exceeded")
        rc = wintypes.DWORD()
        code = bind(
            "GetExitCodeProcess", [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        )
        check(
            code(handle, ctypes.byref(rc)) and rc.value == 0,
            "controller returned nonzero",
        )
    finally:
        close(handle)


def main(name):
    from scripts.spot_train_scratch import _offline

    sys.addaudithook(_offline)
    check(re.fullmatch(r"[0-9]{8}T[0-9]{6}-[1-9][0-9]{0,9}", name), "invalid run")
    run = store.safe_path(ROOT / "runs" / name)
    out = ROOT / "audit" / name
    with store.exclusive(out / "readout.lock"):
        _p, train = training(ROOT, run)
        print("confirmed training", train["steps"], flush=True)
        if not (run / "complete.json").is_file():
            check(os.name == "nt", "only existing Windows pipeline")
            wait_for_exit(
                int(name.split("-")[-1]),
                datetime.strptime(name.split("-")[0], "%Y%m%dT%H%M%S")
                .replace(tzinfo=UTC)
                .timestamp(),
            )
        details = evaluate(ROOT, run)
        store.publish_file(out / "comparison.json", data=store.encode(details))
        store.publish_file(out / "comparison.md", data=render(details).encode("utf8"))
        store.publish_file(
            out / "readout.json",
            data=store.encode(
                {
                    "primary": details["verified_receipt"],
                    "json": store.digest(out / "comparison.json"),
                    "report": store.digest(out / "comparison.md"),
                    "execution": "none",
                    "promotion": False,
                }
            ),
        )
        print("comparison verified", out, flush=True)


if __name__ == "__main__":
    check(len(sys.argv) == 2, "supply one original run id")
    main(sys.argv[1])
