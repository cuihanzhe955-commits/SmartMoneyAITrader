"""One-off postprocessor; this module never starts the parent, network data or a trading task."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_stress_finish as proof
from scripts import spot_stress_readout as audit
from scripts import spot_train_scratch as scratch

check, read = store.require, proof.read
ROOT = Path("artifacts/dec16-pickbias-v1")
SOURCE = Path("artifacts/dec16-conditional-v1")
JOB = "20261216T143807-53016"
RUN = SOURCE / "runs" / JOB
PLAN = "f24a991d305c13cbfe2d7c4dcde0a868f7e1498b73230e62d953be2a06cef915"
MODEL = "ed29c88373d8ecd93019f5db0b674878d4dc053a958c994c0ceb7d575be9fb95"
NAMES = {
    "spread": "原混合",
    "choice": "现金模型",
    "factor": "拆分模型",
    "conditional": "区分涨跌",
    "residual_guard": "区分涨跌＋入场纠偏（探索）",
}


def code():
    return {
        f.as_posix(): store.digest(f)
        for pattern in ("scripts/spot_pickbias_*.py", "tests/test_spot_pickbias_*.py")
        for f in sorted(Path(".").glob(pattern))
    }


def identify():
    p = read(SOURCE / "protocol.json", PLAN)
    proof.check_stage(RUN, "train")
    check(
        p["primary"] == "conditional"
        and not any(p["permissions"].values())
        and p["costs"] == audit.COSTS
        and all(store.digest(Path(k)) == v for k, v in p["code"].items()),
        "trial changed",
    )
    spec = read(SOURCE / "models/model.json", MODEL)
    check(
        read(SOURCE / "sealed.json") == {"model": MODEL, "protocol": PLAN}
        and read(SOURCE / "replicas.json")["model"] == MODEL
        and spec["protocol"] == PLAN
        and [m["seed"] for m in spec["members"]] == p["seeds"],
        "model drift",
    )
    stats = audit.device_counts(
        spec["members"], epochs=p["epochs"], stride=p["save_every"]
    )
    logs = (RUN / "train.log").read_text("utf8").splitlines()
    for member in spec["members"]:
        check(
            store.digest(SOURCE / "models" / member["file"]) == member["sha256"],
            "weight drift",
        )
        rows = [s.split() for s in logs if s.startswith("saved " + member["job"] + " ")]
        check(
            [s[3] for s in rows] == member["devices"]
            and int(rows[-1][2]) == sum(member["steps"].values()),
            "unexpected optimizer log",
        )
    return p, stats


def freeze(test, prior):
    p, stats = identify()
    check(
        not (RUN / "monthly-verification-start.json").exists()
        and not any(SOURCE.glob("*-result.json"))
        and not (SOURCE / "verified.json").exists(),
        "do not register a new shadow rule after evaluation starts",
    )
    receipt = read(ROOT / "audit" / test)
    check(
        receipt["rc"] == 0
        and receipt["stable"]
        and receipt["offline"]
        and receipt["cleaned"]
        and receipt["code"] == code()
        and receipt["log_hash"] == store.digest(ROOT / "audit" / receipt["log"]),
        "invalid tests",
    )
    check(
        "B boundary reproduced legacy books"
        in (ROOT / "audit" / prior).read_text("utf8"),
        "unverified old books",
    )
    plan = {
        "target": PLAN,
        "weights": MODEL,
        "steps": stats,
        "code": code(),
        "parent": JOB,
        "prior": store.digest(ROOT / "audit" / prior),
        "test": store.digest(ROOT / "audit" / test),
        "calibration": store.digest(ROOT / "calibration.json"),
        "registered": datetime.now(UTC).isoformat(),
        "groups": p["groups"],
        "research": "The 12 assets are shared with the unscored conditional trial. Same calendar, no independent date claim. Fit no threshold on target prices. Main and supplemental books remain separate.",
        "method": "Penalize only residual overprediction on the conditional arm's selected trades after the original universal debit. Decision time +721 minutes, last 28 days, clip residual at +/-300 bp, denominator n+14, debit between 0 and 100 bp. Re-check margin after costs. Veto only, no replacements.",
        "robustness": "Positive both groups under base and doubled slip, with original and re-ranked best week removed. Also report active weeks, rejected wins/losses and DD. No automatic promotion.",
        "execution": "none",
        "promotion": False,
    }
    store.publish_file(ROOT / "protocol.json", data=store.encode(plan))
    print("pre-registered", store.digest(ROOT / "protocol.json"), stats, flush=True)


def records():
    p, stats = identify()
    policy = read(ROOT / "protocol.json")
    check(
        policy["code"] == code()
        and policy["target"] == PLAN
        and policy["weights"] == MODEL
        and policy["steps"] == stats
        and policy["calibration"] == store.digest(ROOT / "calibration.json"),
        "rule drift",
    )
    for stage in proof.STAGES[1:]:
        rec = proof.check_stage(RUN, stage)
    check(
        datetime.fromisoformat(policy["registered"])
        < datetime.fromisoformat(rec["started"]),
        "late registration",
    )
    end = read(RUN / "complete.json")
    verified = read(SOURCE / "verified.json", end["primary"])
    check(
        verified["verified"]
        and verified["execution"] == end["execution"] == "none"
        and not (verified["promotion"] or end["promotion"])
        and verified["boundary"] == end["boundary"]
        and store.digest(SOURCE / "REPORT.md") == verified["report"],
        "missing parent verification",
    )
    for kind in ("result", "boundary"):
        index = read(SOURCE / (kind + ".json"), verified[kind])
        check(
            index["groups"] == {g: verified["groups"][g][kind] for g in ("A", "B")},
            "incomplete results",
        )
    original = read(SOURCE / "comparison.json", verified["comparison"])
    return p, verified, original


def fmt(value):
    return "样本不足" if value is None else f"{value:+.4f}"


def render(results, steps):
    out = [
        "# 区分涨跌后的收益、回撤与涨幅高估复核",
        "",
        f"实测训练更新 CUDA {steps['cuda']} 步，CPU {steps['cpu']} 步。各组各方案起始 400 USDT，每笔 25 USDT，持有 12 小时。单边手续费 0.10%，滑点 0.15% 与 0.30%。主样本、月初补充分别结算。金额单位 USDT，回撤为逐分钟可退出净值最大回撤。",
        "",
        "压力档固定成交币种、时点及数量，按 UTC 入场周分别剔除常规最佳周和压力档最佳周。单周及无交易情况标为样本不足。探索方案仅可拦截原信号，不补仓。新币共享 2025-10 到 2026-11 的日历，没有新日期验证或自动上线。",
    ]
    for key in ("A-result", "B-result", "A-boundary", "B-boundary"):
        a = results[key]
        out += [
            "",
            f"## {key[0]} 组 · " + ("主样本" if "result" in key else "月初补充"),
            "",
            "|模型|成交|净收益|回撤|去最佳周|双滑点|双滑点回撤|双滑点去原最佳周|双滑点再排最佳周后剔除|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, name in NAMES.items():
            b = a["books"][arm]
            raw, stress, ex = b["base"], b["stress"], b["exclusions"]
            out.append(
                f"|{name}|{raw['tickets']}|{fmt(raw['net'])}|{raw['drawdown_pct']:.4f}%|{fmt(ex['base_ex'])}|{fmt(stress['net'])}|{stress['drawdown_pct']:.4f}%|{fmt(ex['same_week_ex'])}|{fmt(ex['stress_ex'])}|"
            )
        c = a["books"]["residual_guard"]["excluded"]["base"]
        out += [
            "",
            f"纠偏拦截 {c['blocked']} 笔，其中原本盈利 {c['blocked_winners']} 笔。避免损失 {c['avoided_loss']:.4f}，错过盈利 {c['missed_profit']:.4f}。",
            "",
            "毛收益预测误差以基点计，100 基点等于 1 个百分点。偏差等于预测减实际。平均高估只保留误差正部，再对全体取平均。共同风控集合、同一批旧入场与新入场用于区分交易选择变化和预测改善。",
            "",
            "|样本|模型|数量|预期|实际|偏差|绝对误差|平均高估|",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for pop, label in (
            ("own_entries", "各自成交"),
            ("common_safe", "共同风控通过"),
            ("old_entries", "固定拆分模型入场"),
            ("new_entries", "固定涨跌模型入场"),
        ):
            for arm, name in NAMES.items():
                item = a["bias"][pop][arm]
                values = "|".join(
                    fmt(item[x])
                    for x in (
                        "expected_bp",
                        "observed_bp",
                        "signed_bp",
                        "absolute_bp",
                        "overshoot_bp",
                    )
                )
                out.append(f"|{label}|{name}|{item['count']}|{values}|")
    return ("\n".join(out) + "\n").encode("utf8")


def analyze():
    from scripts import spot_conditional_fit as fit
    from scripts import spot_pickbias_replay as replay

    p, verified, comparison = records()
    inv = fit.archives.inventory(p)
    results = {}
    for g in ("A", "B"):
        for kind, (rec, rows), block, mask in replay.records(fit, p, inv, verified, g):
            key = g + "-" + kind
            check(rec["primary"] == "conditional", "unrecognized model")
            r = replay.investigate(rec, rows, block, mask)
            for arm in replay.ARMS:
                check(
                    r["books"][arm] == comparison[key][arm],
                    "independent verification differs",
                )
            results[key] = r
            print("verified", key, flush=True)
    check(verified == records()[1], "input drift")
    store.publish_file(ROOT / "evidence.json", data=store.encode(results))
    store.publish_file(
        ROOT / "REPORT.md", data=render(results, read(ROOT / "protocol.json")["steps"])
    )


def run():
    import time

    check(
        os.name == "nt" and Path.cwd().resolve() == Path(__file__).resolve().parents[1],
        "wrong environment",
    )
    with store.exclusive(ROOT / "verification.lock"):
        if (ROOT / "complete.json").exists():
            raise ValueError("already reviewed")
        _, stats = identify()
        check(read(ROOT / "protocol.json")["code"] == code(), "changed assessment")
        print("training verified", stats, flush=True)
        if not (RUN / "complete.json").exists():
            proof.wait_for_exit(
                53016, datetime(2026, 12, 16, 14, 38, 7, tzinfo=UTC).timestamp()
            )
        records()
        started = time.monotonic()
        py = Path("artifacts/dec12-weekly-gpu/env/Scripts/python.exe").absolute()
        child = "import sys;from scripts.spot_train_scratch import _offline,_worker;_worker(False);sys.addaudithook(_offline);from scripts.spot_pickbias_finish import analyze;analyze()"
        with scratch.scratch() as tmp:
            env = scratch.environment(tmp)
            env.update(
                OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2"
            )
            rc = subprocess.call(
                [str(py), "-s", "-B", "-X", "utf8", "-u", "-c", child],
                env=env,
                stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW
                | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )
        check(rc == 0 and not tmp.exists(), "review failed")
        store.publish_file(
            ROOT / "complete.json",
            data=store.encode(
                {
                    "source": store.digest(SOURCE / "verified.json"),
                    "protocol": store.digest(ROOT / "protocol.json"),
                    "report": store.digest(ROOT / "REPORT.md"),
                    "evidence": store.digest(ROOT / "evidence.json"),
                    "drive": tmp.drive,
                    "cleaned": True,
                    "rc": rc,
                    "seconds": round(time.monotonic() - started, 3),
                    "execution": "none",
                    "promotion": False,
                }
            ),
        )
        print("verified", ROOT / "REPORT.md", flush=True)


if __name__ == "__main__":
    check(len(sys.argv) == 1, "one fixed run only")
    sys.addaudithook(scratch._offline)
    run()
