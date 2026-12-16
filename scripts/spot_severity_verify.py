"""Readback, paired attribution, and weekly diagnostics for the offline severity comparison."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_verify as audit
from scripts import spot_model_store as store
from scripts import spot_severity_archives as archives
from scripts import spot_severity_assess as assess
from scripts import spot_severity_eval as replay
from scripts import spot_severity_fit as fit
from scripts import spot_severity_ledger as ledger
from scripts import spot_tail_comparison as comparator
from scripts import spot_tail_data as d

check = store.require
ROOT = fit.ROOT


def paired_weeks(stamps, weeks):
    """Same weeks, including no-trade weeks. A sensitivity check, not a promotion rule."""
    calendar = sorted({comparator.week(int(t)) for t in stamps})
    before = weeks["roles_memory"]["weeks"]
    after = weeks["joint"]["weeks"]
    check(len(calendar) and (set(before) | set(after)) <= set(calendar), "unknown week")
    delta = np.array([after.get(w, 0.0) - before.get(w, 0.0) for w in calendar])
    out = {
        "scheduled": len(calendar),
        "changed": int(np.count_nonzero(np.abs(delta) > 1e-8)),
        "better": int(np.count_nonzero(delta > 1e-8)),
        "worse": int(np.count_nonzero(delta < -1e-8)),
        "delta": float(delta.sum()),
        "resample_95": None,
    }
    if len(calendar) >= 12 and out["changed"] >= 4:
        rng = np.random.default_rng(20261215)
        replace = rng.choice(delta, size=(5000, len(delta)), replace=True)
        out["resample_95"] = np.quantile(replace.sum(1), [0.025, 0.975]).tolist()
    return out


def decisions(v):
    allowed = v["roles_memory_flag"]
    costs = 0.5 * (v["old_pred"] + v["fresh_pred"])
    net = (costs * 0.9985 * 0.999 + 1e4 * (0.9985 * 0.999 - 1.0015 * 1.001)) / (
        1.0015 * 1.001
    )
    mask = allowed & (net > 0) & (v["fresh_extreme"] < 0.25)
    check(
        np.array_equal(v["joint_flag"], mask)
        and np.allclose(costs, v["joint_pred"], rtol=0, atol=1e-9)
        and np.allclose(net, v["joint_net"], rtol=0, atol=1e-8),
        "joint gate differs",
    )
    truth = v["truth"].reshape(-1, 8)
    broad = (truth[:, 2] + truth[:, 4]) / 2
    state = np.ones(len(broad), dtype=np.int64)
    state[broad < -50] = 0
    state[broad > 50] = 2
    check(np.array_equal(np.repeat(state, 8), v["environment"]), "wrong market outcome")


def grouped(journal, values):
    positions = {int(s): j for j, s in enumerate(values["timestamp"][::8])}
    groups = {}
    for arm in ("roles_memory", "joint"):
        labels = Counter()
        returns = {}
        for ticket in journal:
            if ticket["arm"] != arm:
                continue
            i = positions[ticket["time"]] * 8
            # Group by forecast, not by a regime observable only at the exit.
            group = ("bear", "neutral", "bull")[
                int(
                    np.argmax(
                        [values["fresh_" + k][i] for k in ("bear", "neutral", "bull")]
                    )
                )
            ]
            labels[group] += 1
            returns[group] = returns.get(group, 0.0) + float(
                ticket["cashflows"]["base"]["net"]
            )
        groups[arm] = {
            k: {"n": labels[k], "net": returns.get(k, 0.0)}
            for k in ("bear", "neutral", "bull")
        }
    return groups


def panel(p, spec, name):
    folder = ROOT / name
    result = d.read(store.safe_path(folder / "result.json"))
    proof = d.read(store.safe_path(folder / "before.json"))
    check(
        result["before"] == store.digest(folder / "before.json")
        and result["panel"] == name
        and proof["model"] == store.digest(fit.OUT / "model.json")
        and proof["protocol"] == fit.LOCK
        and proof["seal"] == store.digest(ROOT / "sealed.json")
        and proof["archives"] == store.digest(ROOT / ("archives-" + name + ".json"))
        and proof["evaluation"] == store.digest(replay.__file__)
        and all(
            store.digest(Path("scripts") / f) == h for f, h in proof["code"].items()
        )
        and result["tickets"] == store.digest(folder / "tickets.jsonl")
        and result["predictions"] == store.digest(folder / "forecasts.npz")
        and result["execution"] == "none"
        and not result["promotion"],
        "evidence hash mismatch",
    )
    with np.load(folder / "forecasts.npz", allow_pickle=False) as npz:
        v = {key: npz[key] for key in npz}
    journal = [
        json.loads(row) for row in (folder / "tickets.jsonl").read_bytes().splitlines()
    ]
    assets = p["panels"][name]["assets"]
    config = {
        **p,
        "assets": assets,
        "targets": [a for i, a in enumerate(assets) if i not in (2, 4)],
    }
    decisions(v)
    check(
        audit.verify_tickets(result, v, journal, config) == result["ticket_totals"],
        "different journal totals",
    )
    risks = assess.diagnostics(v, spec["calibration"], proof["median"])
    check(
        store.encode(risks) == store.encode(result["risks"]),
        "different forecasts or risks",
    )
    gate = assess.decision(
        result["monthly"],
        result["total"],
        result["coverage"],
        risks,
        result["attribution"],
    )
    check(gate == result["verdict"], "changed verdict")
    files = archives.inventory(p, name)
    books = ledger.reconcile(p, name, files, v, result["total"])
    check(
        store.encode(books) == store.encode(result["independent"]),
        "changed price ledger",
    )
    weeks = replay.verify_weeks(journal, books["books"])
    check(
        store.encode(weeks) == store.encode(result["weeks"]), "changed weekly breakdown"
    )
    week_delta = paired_weeks(books["timestamps"], weeks)
    change = books["changes"]["base"]["roles_memory_to_joint"]
    check(
        change["added"]["n"] == 0 and abs(week_delta["delta"] - change["delta"]) < 1e-7,
        "new or lost ticket",
    )
    groups = grouped(journal, v)
    for arm, parts in groups.items():
        book = books["books"][arm]["base"]
        check(
            sum(x["n"] for x in parts.values()) == book["tickets"]
            and abs(sum(x["net"] for x in parts.values()) - book["net"]) < 1e-7,
            "regime grouping changed trades",
        )
    print(name, "readback", len(journal), "trades, passed", gate["passed"], flush=True)
    return {
        "sha256": store.digest(folder / "result.json"),
        "archives": len(files),
        "tickets": len(journal),
        "decision_times": len(books["timestamps"]),
        "observations": int(v["eligible"].sum()),
        "reconciled": True,
        "passed": gate["passed"],
        "regime_groups": groups,
        "weekly_change": week_delta,
    }


def main():
    p, spec = fit.validated()
    case = d.read(ROOT / "incident-recheck.json")
    check(
        not case["counted"]
        and case["row"]["roles_memory_flag"]
        and case["row"]["joint_flag"] == (not case["reasons"]),
        "change in known case",
    )
    results = {k: panel(p, spec, k) for k in ("cross", "recent")}
    outcome = {
        "protocol": fit.LOCK,
        "model": store.digest(fit.OUT / "model.json"),
        "verifier": store.digest(__file__),
        "case": store.digest(ROOT / "incident-recheck.json"),
        "panels": results,
        "joint_pass": all(q["passed"] for q in results.values()),
        "live": False,
        "promoted": False,
        "execution": "none",
    }
    store.publish_file(ROOT / "verified.json", data=store.encode(outcome))


if __name__ == "__main__":
    main()
