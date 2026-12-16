"""Assemble verified historical study totals and a separate failed pilot. No trading routes."""

from __future__ import annotations

import re

from scripts import spot_shadow_data as ds, spot_shadow_gpu_compare as compare
from scripts.spot_shadow_attribution import FROZEN, PUBLISHED, strict
from scripts.spot_shadow_repeat import confirm_models

ROOT = ds.ROOT / "gpu2"
ATTRIBUTION = "e79858dbbda473244c927285123ba00ec9c028b80612f32efd28a72a72e67f25"
PILOT = "bab5885c8a08789b08c4a4c2d97406a8d4a6c905c2c9d6fc67b8d2fb7b678af6"
REPRO = "38929ce72355f43d010f8dd789792cb065996e9f832a25825fd8e1847362dd0b"


def members(folder, group, count):
    rows = group["members"]
    ds.check(
        len(rows) == count and len({r["seed"] for r in rows}) == count,
        "incomplete GPU ensemble",
    )
    for row in rows:
        name = row["file"]
        ds.check(
            re.fullmatch(r"(?:gpu|tcn)-[0-9]+\.npz", name)
            and name.endswith(f"-{row['seed']}.npz"),
            "unknown GPU member",
        )
        path = folder / name
        ds.check(
            not path.is_symlink() and ds.digest(path) == row["sha256"],
            "GPU member differs",
        )
    return dict(
        n=count,
        windows=group.get("n", group.get("train_windows")),
        parameters=sum(r["parameters"] for r in rows),
        max_error=max(r["parity_gap"] for r in rows),
    )


def payoff(rows, level):
    ds.check(level in {"net", "stress_net"} and rows, "no economic observations")
    wins = [r[level] for r in rows if r[level] > 0]
    losses = [r[level] for r in rows if r[level] < 0]
    return dict(
        wins=len(wins),
        losses=len(losses),
        average_win=sum(wins) / len(wins) if wins else None,
        average_loss=sum(losses) / len(losses) if losses else None,
    )


def evidence(capture, *, finished):
    five, four = ROOT / "ensemble", ROOT / "four_hour/six"
    q4 = strict(five / "holdout.json", PUBLISHED)
    q1 = strict(four / "report.json", FROZEN)
    analysis = strict(four / "attribution.json", ATTRIBUTION)
    demo = strict(ROOT / "pilot/closed.json", PILOT)
    ds.check(
        q4["authority"] == "offline-paper-only"
        and analysis["frozen"] == FROZEN
        and analysis["scope"] == "offline_price_sensitivity_only"
        and all(
            r["gate"]["execution"] == "none" and r["gate"]["profit_verified"] is False
            for r in (q4, q1)
        )
        and demo["authority"] == "never"
        and demo["eligibility"] == "DO_NOT_PROMOTE"
        and demo["capture"] == capture
        and demo["audit"]["lock"]["model"] == q4["trainer"]
        and not demo["complete"]
        and demo["n"] == demo["audit"]["predictions"] == 0,
        "wrong historical study or pilot",
    )
    if finished:
        ds.check(ds.encode(compare.score()) == ds.encode(demo), "pilot differs")
    short = strict(five / "model.json", q4["trainer"])
    long = strict(four / "model.json", q1["model"])
    repro = strict(ROOT / "repeat01/replication.json", REPRO)
    replica_count = 0
    for label, folder, original in (
        ("five", five, q4["trainer"]),
        ("four", four, q1["model"]),
    ):
        rerun = confirm_models(
            folder, folder.parent / "repeat01", original, horizon=label == "four"
        )
        seal = repro["records"][label]
        ds.check(
            seal["forecasts_equal"] is True
            and seal["reported_sha"] == (FROZEN if label == "four" else PUBLISHED)
            and all(seal[k] == v for k, v in rerun.items()),
            "GPU reproduction differs",
        )
        replica_count += len(rerun["same_weights"])
    ds.check(
        short["gpu"] == long["gpu"] and short["torch"] == long["torch"],
        "inconsistent CUDA environment",
    )
    ds.check(
        ds.digest(four / "hypothetical.json") == q1["ledger_sha256"], "ledger changed"
    )
    stats = analysis["attribution"]
    base = q1["pooled"]["books"]["signal"]["base"]
    ds.check(
        stats["n"] == base["tickets"]
        and stats["moments"] == base["groups"]
        and abs(stats["net"] - base["net"]) < 1e-8,
        "ticket reports differ",
    )
    return dict(
        gpu=short["gpu"],
        replicas=replica_count,
        torch=short["torch"],
        five=members(five, short["candidate"], 6),
        reference=members(five, short["historical"], 3),
        four=members(four, long, 6),
        peak=[short["peak_allocated"], long["peak_bytes"]],
        elapsed=[m["finished"] - m["started"] for m in (short, long)],
        minute=dict(total=q4["pooled"], monthly=q4["monthly"], days=q4["days"]),
        hour=dict(
            total=q1["pooled"],
            monthly=q1["monthly"],
            stats=stats,
            timestamps=analysis["moments"],
            curve=analysis["paths"],
            payoff={
                m: payoff(analysis["observations"], k)
                for m, k in (("base", "net"), ("stress", "stress_net"))
            },
        ),
        pilot=dict(
            issued=demo["audit"]["predictions"],
            scored=demo["n"],
            reason=demo["audit"]["tail"]["reason"],
            ignored=demo["audit"]["unseen"],
        ),
        hash=[q4["trainer"][:12], q1["model"][:12]],
    )
