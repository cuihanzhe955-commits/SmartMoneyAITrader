"""Reproduce the frozen adaptive filters and their paths before the next experiment."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from math import fsum
from pathlib import Path

from scripts import spot_model_store as store
from scripts import spot_quality_audit as audit

ROOT = Path("artifacts/dec16-exitguard-v1")
PREVIOUS = Path("artifacts/dec16-adapt-v1")
ARMS = ("peer", "relay", "spread", "quality", "rolling", "relative", "adapt")
NEW = ("rolling", "relative", "adapt")
check = store.require


def diagnose():
    root = PREVIOUS

    def read(name):
        return json.loads((root / name).read_bytes())

    def sha(name):
        return store.digest(root / name)

    v = read("verified.json")
    run = "runs/20261216T101027-52628/"
    c = read(run + "complete.json")
    check(
        c["primary"] == sha("verified.json")
        and c["boundary"] == sha("boundary.json")
        and v["verified"]
        and v["report"] == sha("REPORT.md")
        and v["execution"] == c["execution"] == "none"
        and not v["promotion"],
        "receipt mismatch",
    )
    for name in ("train", "monthly-history", "monthly-verification"):
        r = read(run + name + "-end.json")
        check(
            r["exit_code"] == 0
            and r["scratch_removed"]
            and sha(run + name + ".log") == r["log_sha256"],
            "failed or altered stage",
        )
    p = read("protocol.json")
    summary = {
        "source": v["result"],
        "boundary_hash": v["boundary"],
        "forecast_hash": sha("forecasts.npz"),
        "exploratory": True,
        "execution": "none",
        "finished": c["end"],
    }
    for tab, prefix in (("result", ""), ("boundary", "boundary-")):
        r = read(tab + ".json")
        check(
            sha(tab + ".json") == v[tab]
            and r["reconciled"]
            and r["execution"] == "none"
            and not r["promotion"],
            "unverified ledger",
        )
        for file, k in [
            ("protocol.json", "plan"),
            ("models/model.json", "model"),
            ("archives.json", "archive"),
            (prefix + "tickets.jsonl", "tickets_sha"),
            (prefix + "choices.jsonl", "choices_sha"),
            (prefix + "forecasts.npz", "forecast_sha"),
        ]:
            check(sha(file) == r[k], "changed artifact")
        rows = [
            json.loads(s)
            for s in (root / (prefix + "tickets.jsonl")).read_bytes().splitlines()
        ]
        trace = {
            z["time"]: z
            for z in map(
                json.loads,
                (root / (prefix + "choices.jsonl")).read_bytes().splitlines(),
            )
        }
        check(len(trace) == r["decisions"], "decision count")
        prices = audit.history(root, [z for z in rows if z["arm"] in ARMS], p)
        out = {}
        for level, slip in audit.LEVELS.items():
            tickets = {
                arm: [z for z in rows if z["arm"] == arm and z["level"] == level]
                for arm in ARMS
            }
            out[level] = {}
            for arm, items in tickets.items():
                b = r["books"][arm][level]
                net, dd, weeks = audit.recompute(items, prices, level)
                check(
                    len(items) == b["tickets"] and weeks == b["weekly"],
                    "ticket/week count",
                )
                audit.near(net, b["net"])
                audit.near(dd, b["drawdown_pct"])
                for k in ("fee", "slip", "gross", "net"):
                    audit.near(fsum(z[k] for z in items), b[k])
                best = max(sorted(weeks), key=weeks.get, default=None)
                check(best == b["best_week"], "wrong week")
                rest = [z for z in items if z["week"] != best]
                if rest:
                    audit.near(
                        audit.recompute(rest, prices, level)[0], b["without_best_week"]
                    )
                else:
                    check(
                        b["without_best_week"] is None, "exclusion requires two weeks"
                    )
                paths = []
                for z in items:
                    path = audit.path(prices, z)

                    def exit_net(j, path=path, z=z, slip=slip):
                        return z["units"] * path[j] * (1 - slip) * 0.999 - z["spent"]

                    audit.near(exit_net(720), z["net"])
                    paths.append(
                        {
                            "time": datetime.fromtimestamp(
                                z["time"] / 1000, UTC
                            ).isoformat(),
                            "asset": z["asset"],
                            "after4": exit_net(240),
                            "after8": exit_net(480),
                            "net": z["net"],
                        }
                    )
                book = {
                    "trades": len(paths),
                    "wins": sum(z["net"] > 0 for z in paths),
                    "weeks": len(weeks),
                    "net": net,
                    "dd": dd,
                    "ex_best": b["without_best_week"],
                    "paths": paths,
                    "net4": fsum(z["after4"] for z in paths),
                    "net8": fsum(z["after8"] for z in paths),
                    "worst3": fsum(sorted(z["net"] for z in paths)[:3]),
                }
                if arm in NEW:
                    prev = {z["time"]: z for z in tickets["quality"]}
                    keep = {z["time"]: z for z in items}
                    check(
                        len(prev) == len(tickets["quality"])
                        and len(keep) == len(items)
                        and keep.keys() <= prev.keys(),
                        "unmatched decision",
                    )
                    for t, z in prev.items():
                        votes = trace[t]["extra_votes"][arm][z["index"]]
                        check((votes < 2) == (t in keep), "incorrect voter action")
                        if t in keep:
                            check(
                                all(
                                    z[k] == keep[t][k]
                                    for k in (
                                        "asset",
                                        "index",
                                        "units",
                                        "spent",
                                        "entry_ms",
                                        "exit_ms",
                                        "net",
                                    )
                                ),
                                "changed ticket",
                            )
                    blocked = [z for t, z in prev.items() if t not in keep]
                    missed = fsum(z["net"] for z in blocked if z["net"] > 0)
                    avoided = -fsum(z["net"] for z in blocked if z["net"] < 0)
                    f = r["filtered"][arm][level]["incremental"]
                    wins = sum(z["net"] > 0 for z in blocked)
                    check(
                        wins == f["would_win"] and len(blocked) == f["skipped"],
                        "veto count",
                    )
                    audit.near(missed, f["profit_missed"])
                    audit.near(avoided, f["loss_avoided"])
                    audit.near(net - out[level]["quality"]["net"], avoided - missed)
                    book.update(
                        missed=wins,
                        blocked=len(blocked),
                        missed_net=missed,
                        avoided_net=avoided,
                        vetoes=[(z["asset"], z["week"], z["net"]) for z in blocked],
                    )
                out[level][arm] = book
        summary[tab] = out
    return summary
