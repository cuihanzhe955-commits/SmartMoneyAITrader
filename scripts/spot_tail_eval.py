"""Audit-only evaluation. Runs once the three members and both calibration methods are sealed."""

import json
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_confirmation as confirm
from scripts import spot_calibrated_model as previous
from scripts import spot_calibrated_verify as audit
from scripts import spot_edge_eval as score
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr
from scripts import spot_tail_data as d
from scripts import spot_tail_fit as fit
from scripts import spot_tail_incident as incident
from scripts import spot_tail_model as m

ROOT, OUT, check = d.ROOT, d.ROOT / "holdout", store.require
DIAGNOSTICS = ("tail_raw", "tail_affine", "tail_no_guard")


def predictions(torch, models, spec, bars, tape, idx):
    x, s = d.causal(bars, tape, idx, spec["data"]["norm"])
    check(len(models) == 6, "missing paired models")
    raw = fit.forecast(torch, models[:3], x, s)
    scratch = fit.forecast(torch, models[3:], x, s)
    correction = spec["calibration"]
    adj = m.adjust(raw, s, correction["groups"])
    affine = correction["affine"]
    shrink = {
        **adj,
        "pred": raw["pred"] * affine["slope"] + affine["intercept"],
        "sd": raw["sd"] * affine["slope"],
    }
    values = {"eligible": score.model.investible(len(x)), "vol_scale": s}
    for name, data in (
        ("tail_raw", raw),
        ("tail_affine", shrink),
        ("tail_no_guard", adj),
        ("tail_scratch", m.adjust(scratch, s, spec["scratch_calibration"]["groups"])),
        ("tail", adj),
    ):
        m.attach(values, name, data)
    values["tail_no_guard_flag"] = previous.select(
        adj["pred"], adj["loss"], values["eligible"]
    )
    return values


def load_models(torch, spec):
    return [
        m.load(torch, fit.parent.read_weights(d.OUT / e["file"], e["sha256"]))
        for e in spec["members"]
    ]


def attach(torch, p, files, spec, models, baseline, random):
    prior = confirm.blocks(torch, p, files, baseline, random)
    for month in p["holdout"]:
        d.arch.ds.yield_for_desk()
        rows = [confirm.read(files, s, month) for s in p["assets"]]
        bars, tape = (np.stack(a, axis=1) for a in zip(*rows, strict=True))
        idx = np.arange(1679, len(bars) - 241, 240)
        # Score proposed forecasts before even obtaining the prior study's realised labels.
        before = predictions(torch, models, spec, bars, tape, idx)
        drawn = m.adverse(bars, idx)
        label, drop = d.pf.label(bars, idx)
        actual, (stamps, paths, v, arms), stats = next(prior)
        check(
            month == actual
            and np.array_equal(stamps, d.arch.rd.start(month) + (idx + 1) * 60000)
            and np.array_equal(label, v["truth"])
            and np.array_equal(drop, v["drop"])
            and np.array_equal(before.pop("eligible"), v["eligible"])
            and not (set(v) & set(before)),
            "mismatched controls or rows",
        )
        check(
            np.array_equal(drawn, (1e4 * (1 - paths.min(1) / paths[:, 0])).ravel()),
            "adverse path mismatch",
        )
        v.update(before)
        v["observed_adverse"] = drawn
        yield month, (stamps, paths, v, arms), stats
    check(next(prior, None) is None, "unexpected extra month")


def risk(v, spec):
    mask = v["eligible"]
    y, draw, drop, s = (
        v[k][mask] for k in ("truth", "observed_adverse", "drop", "vol_scale")
    )
    raw = {
        k: v["tail_" + k][mask]
        for k in ("pred", "downside", "adverse", "extreme", "loss", "crash", "q90")
    }
    result = m.metrics(raw, y, draw, drop, s)
    const = spec["calibration"]["constants"]
    events = draw >= m.EXTREME - 1e-9
    veto = raw["extreme"] >= 0.25
    cutoff = raw["q90"] < draw
    qerr = draw - const["q90"]
    result.update(
        baseline_tail_brier=float(np.mean((events - const["extreme"]) ** 2)),
        baseline_downside_mae=float(np.abs(y[y < 0] + const["downside"]).mean()),
        baseline_adverse_mae=float(np.abs(draw - const["adverse"]).mean()),
        baseline_q90_pinball_bp=float(np.maximum(0.9 * qerr, -0.1 * qerr).mean()),
        vetoes=int(veto.sum()),
        caught=int((veto & events).sum()),
        missed=int((~veto & events).sum()),
        false_alerts=int((veto & ~events).sum()),
        q90_breaches=int(cutoff.sum()),
        recall=float(veto[events].mean()),
        precision=float(events[veto].mean()) if veto.any() else None,
        extreme_from_chosen=int((events & v["tail_flag"][mask]).sum()),
        old_dip_brier=float(np.mean((v["cal15_loss"][mask] - drop) ** 2)),
    )
    return result


def funnel(v):
    decision = {}
    eligible = v["eligible"]
    for a in ("raw15", "cal15", *DIAGNOSTICS, "tail"):
        gross = v[a + "_pred"]
        net = v[a + "_net"]
        margin = net - 12.5 * v[a + "_loss"]
        allowed = eligible & (margin > 0)
        budget = allowed.copy()
        if a in ("tail_raw", "tail", "tail_affine"):
            budget &= margin > 0.05 * v[a + "_excess"]
            allowed = budget & (v[a + "_extreme"] < 0.25)
        check(
            np.array_equal(
                allowed.reshape(-1, 8).any(1), v[a + "_flag"].reshape(-1, 8).any(1)
            ),
            "entry funnel mismatch",
        )
        rows = v[a + "_flag"]
        decision[a] = {
            "universe": int(eligible.sum()),
            "positive_after_cost": int(((net > 0) & eligible).sum()),
            "after_dip_allowance": int(((margin > 0) & eligible).sum()),
            "after_severity": int(budget.sum()),
            "after_tail_veto": int(allowed.sum()),
            "entries": int(rows.sum()),
            "max_gross_bp": float(gross[eligible].max()),
            "chosen_mean_predicted_bp": float(gross[rows].mean())
            if rows.any()
            else None,
            "chosen_mean_realized_bp": float(v["truth"][rows].mean())
            if rows.any()
            else None,
        }
    return decision


def verdict(monthly, total, coverage, stats, tickets):
    def mapped(record):
        return {
            ("edge" if k == "tail" else k): v
            for k, v in record.items()
            if k not in DIAGNOSTICS
        }

    verdict = score.assess(
        {k: mapped(v) for k, v in monthly.items()}, mapped(total), coverage
    )
    failures = verdict["failures"]
    for name in ("tail_brier", "downside_mae", "adverse_mae"):
        if stats[name] >= stats["baseline_" + name]:
            failures.append("risk:" + name)
    if total["tail"]["quality"]["mae"] >= total["scratch"]["quality"]["mae"]:
        failures.append("mae_vs_scratch")
    if total["tail_raw"]["quality"]["mae"] >= total["scratch"]["quality"]["mae"]:
        failures.append("unadjusted_mae_vs_scratch")
    for level, row in confirm.attribution(tickets, "tail").items():
        if (row["without_best_ticket"] or 0) <= 0:
            failures.append(level + ":remove_best_ticket")
    verdict["passed"] = not failures
    return verdict


def assess(batches, monthly, coverage, p, spec):
    whole = score.ev.pool(batches)
    total = score.analyze(whole, p["assets"])
    score.fe.reconcile(monthly, total, p["arms"])
    tickets = [r for arm in p["arms"] for r in score.tickets(whole, p["assets"], arm)]
    totals = audit.verify_tickets({"total": total}, whole[2], tickets, p)
    stats = risk(whole[2], spec)
    verdict0 = verdict(monthly, total, coverage, stats, tickets)
    return (
        {
            "total": total,
            "risk": stats,
            "funnel": funnel(whole[2]),
            "verdict": verdict0,
            "net_audit": totals,
            "attribution": confirm.attribution(tickets, "tail"),
        },
        whole[2],
        tickets,
    )


def incident_recheck(torch, nets, spec):
    # This known example is not counted in either new quarter.
    bars, tape, _ = incident.archives(confirm.plan(), confirm.OUT / "archives.json")
    end = (incident.TIME - d.arch.rd.start(incident.MONTH)) // 60000 - 1
    v = predictions(
        torch, nets, spec, bars[: end + 1], tape[: end + 1], np.array([end])
    )
    fields = (
        "pred",
        "net",
        "loss",
        "extreme",
        "excess",
        "downside",
        "adverse",
        "q90",
        "flag",
    )
    return {
        a: {k: v[a + "_" + k][7].item() for k in fields}
        for a in ("tail_raw", "tail_no_guard", "tail")
    }


def table(title, r):
    lines = [
        f"## {title}",
        "",
        "| 版本 | 成交 | 毛额 | 手续费 | 滑点 | 净额 | 最大回撤 | 双倍滑点净额 | 去最佳周净额 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def num(x):
        return f"{x:.4f}" if x is not None else "—"

    for arm in (
        "old",
        "ssl",
        "raw15",
        "cal15",
        "tail_raw",
        "tail_scratch",
        "tail_affine",
        "tail_no_guard",
        "tail",
    ):
        book = r["total"][arm]["books"]["signal"]
        b = book["base"]
        row = [
            arm,
            str(b["tickets"]),
            *[num(b[k]) for k in ("gross", "fee", "slip", "net")],
            (num(b["drawdown_pct"]) + "%") if b["tickets"] else "—",
            num(book["stress"]["net"]),
            num(b["without_best_week"]),
        ]
        lines.append("| " + " | ".join(row) + " |")
    risk = r["risk"]
    f = r["funnel"]["tail"]
    lines += [
        "",
        (
            f"Tail 在 {f['universe']} 次标的评估中，有 {f['positive_after_cost']} 次预计覆盖往返成本。"
            f"风险扣分和否决后剩 {f['after_tail_veto']} 次，同期择一后入场 {f['entries']} 次。"
        ),
        (
            f"途中下跌至少 3% 共 {risk['events']} 例，预警命中 {risk['caught']} 例、漏报 {risk['missed']} 例、误报 {risk['false_alerts']} 例。"
            f"极端风险 Brier 为 {risk['tail_brier']:.5f}，固定历史频率为 {risk['baseline_tail_brier']:.5f}。"
        ),
        (
            f"下跌时的幅度绝对误差 {risk['downside_mae']:.2f} 基点，校准集常数对照 {risk['baseline_downside_mae']:.2f} 基点。"
            f"途中最大下跌幅度误差 {risk['adverse_mae']:.2f} 基点，常数对照 {risk['baseline_adverse_mae']:.2f} 基点。"
        ),
        f"验收未通过项共 {len(r['verdict']['failures'])} 项，明细见 result.json。",
        "",
    ]
    return lines


def render(r):
    passed = r["passed"]
    heading = "通过本次离线条件，仍需前向验证" if passed else "未通过盈利与风险联合验收"
    lines = [
        "# 四小时现货尾部风险实验",
        "",
        f"**{heading}。** 所有金额为历史模拟 USDT，未启用真实订单或更新工作台。",
        "",
        (
            "每组独立从 400 起算，每次 25。单边手续费 10、滑点 15 基点，压力滑点加倍。无成交保留现金，不计作盈利。"
            "对照 BTC、ETH 行情曾在其他研究中出现。六币联合分钟面板为本地记录中的新评分样本。"
        ),
        "",
        "预先指定 tail 为主模型。tail_raw 不校准，tail_affine 使用原线性方法，tail_no_guard 去掉新增风险扣分，仅作归因。",
        "",
    ]
    for label, part in [
        ("2026 年二季度", r["quarters"]["Q2"]),
        ("2026 年三季度", r["quarters"]["Q3"]),
        ("半年连续资金曲线", r["combined"]),
    ]:
        lines.extend(table(label, part))
    uni = r["known_incident"]["tail"]
    lines += [
        "## 已见的 UNI 反例",
        "",
        (
            f"主模型对此笔的入场结果为{'买入' if uni['flag'] else '未买入'}。"
            f"预测极端下跌概率 {uni['extreme']:.2%}，预测最大不利幅度均值 {uni['adverse']:.1f} 基点。该笔不计入新评分。"
        ),
        "",
        f"协议 `{d.LOCK}`。模型 `{r['evidence']['model']}`。",
    ]
    return ("\n".join(lines) + "\n").encode("utf8")


def evaluate():
    import torch

    torch.set_num_threads(1)
    p, spec = fit.validated()
    _, baseline, random = confirm.pair.validated()
    files = d.inventory(p)
    evidence = {
        "model": d.model_id(),
        "protocol": d.LOCK,
        "archives": store.digest(ROOT / "archives.json"),
        "source": spec["source"],
        "parent": p["parent_model"],
        "code": store.digest(__file__),
    }
    store.publish_file(OUT / "before.json", data=store.encode(evidence))
    check(
        score.books.CAPITAL == 400
        and score.books.TICKET == 25
        and score.books.FEE == tr.FEE
        and score.books.SLIP == tr.SLIP,
        "incorrect cost basis",
    )
    nets = load_models(torch, spec)
    monthly, coverage, batches = {}, {}, []
    for month, batch, stats in attach(torch, p, files, spec, nets, baseline, random):
        coverage[month] = stats
        batches.append(batch)
        monthly[month] = score.analyze(batch, p["assets"])
        print("scored", month, stats["grid"], flush=True)
    check(list(monthly) == p["holdout"], "missing months")
    quarters = {}
    for label, start in (("Q2", 0), ("Q3", 3)):
        months = p["holdout"][start : start + 3]
        quarters[label] = assess(
            batches[start : start + 3],
            {k: monthly[k] for k in months},
            {k: coverage[k] for k in months},
            p,
            spec,
        )[0]
    combined, values, tickets = assess(batches, monthly, coverage, p, spec)
    ledger = b"".join(store.encode(r) + b"\n" for r in tickets)
    store.publish_file(OUT / "tickets.jsonl", data=ledger)
    result = {
        "evidence": evidence,
        "monthly": monthly,
        "coverage": coverage,
        "combined": combined,
        "quarters": quarters,
        "passed": all(v["verdict"]["passed"] for v in [*quarters.values(), combined]),
        "known_incident": incident_recheck(torch, nets, spec),
        "execution": "none",
        "promotion": False,
        "tickets": store.sha(ledger),
        "forecasts": fit.export.publish_npz(OUT / "forecasts.npz", values),
    }
    check(fit.code() == spec["inputs"], "program changed during evaluation")
    store.publish_file(OUT / "result.json", data=store.encode(result))
    store.publish_file(OUT / "RESULTS.md", data=render(result))
    print("reconciled", len(tickets), "offline gate", result["passed"], flush=True)


def verify():
    p, spec = fit.validated()
    files = d.inventory(p)
    result = d.read(OUT / "result.json")
    check(
        result["evidence"]["model"] == d.model_id()
        and result["evidence"]["protocol"] == d.LOCK
        and result["evidence"]["archives"] == store.digest(ROOT / "archives.json")
        and (OUT / "RESULTS.md").read_bytes() == render(result),
        "result drift",
    )
    for name, key in (("tickets.jsonl", "tickets"), ("forecasts.npz", "forecasts")):
        check(store.digest(OUT / name) == result[key], "score artifact drift")
    disks = fit.parent.bk.open_pair()
    for r in spec["members"]:
        params = fit.parent.read_weights(d.OUT / r["file"], r["sha256"])
        check(
            fit.verify_replicas(disks, r, params, p, spec["data"]["rows"]["fit"])
            == r["replicas_per_disk"],
            "checkpoint readback",
        )
    with np.load(OUT / "forecasts.npz", allow_pickle=False) as rec:
        values = dict(rec)
    journal = [
        json.loads(row) for row in (OUT / "tickets.jsonl").read_bytes().splitlines()
    ]
    nets = audit.verify_tickets(result["combined"], values, journal, p)
    check(
        nets == result["combined"]["net_audit"]
        and funnel(values) == result["combined"]["funnel"],
        "ledger readback",
    )
    receipt = fit.parent.rel.locate("tail15-weights", spec["source"])
    paths = [
        ROOT / "archives.json",
        *[
            OUT / f
            for f in (
                "before.json",
                "result.json",
                "RESULTS.md",
                "tickets.jsonl",
                "forecasts.npz",
            )
        ],
    ]
    for f, _ in files.values():
        if f.parent == store.safe_path(ROOT / "public"):
            paths.extend(
                [f.relative_to(Path.cwd()), d.arch._sidecar(f).relative_to(Path.cwd())]
            )
    check(len(paths) == 102, "unexpected backup scope")
    receipt = fit.publish(receipt, "tail15-validation", "tail15-weights", paths)
    store.publish_file(
        ROOT / "verified.json",
        data=store.encode(
            {
                "receipt": receipt,
                "model": d.model_id(),
                "result": store.digest(OUT / "result.json"),
                "paired_checkpoint_sets": len(spec["members"]),
                "tickets": len(journal),
                "reconciled": True,
                "passed": result["passed"],
                "promoted": False,
            }
        ),
    )
