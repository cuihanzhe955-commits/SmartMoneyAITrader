"""Replay the sealed market gate and independently verify the prior price, fee and risk ledger."""

import json
from math import fsum
from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_quality_audit as audit
from scripts import spot_quality_eval as ev
from scripts import spot_quality_policy as policy

ROOT = Path("artifacts/dec16-adapt-v1")
ORIGINAL = ev.fit.ROOT
check = store.require


def verify_book(root, p, r, prefix):
    raw = [
        json.loads(line)
        for line in (root / (prefix + "tickets.jsonl")).read_bytes().splitlines()
    ]
    groups = ("peer", "relay", "quality_peer", "quality")
    rows = [z for z in raw if z["arm"] in groups]
    prices = audit.history(root, rows, p)
    summary = {}
    for arm in groups:
        for level in ("base", "stress"):
            parts = [z for z in rows if z["arm"] == arm and z["level"] == level]
            net, dd, weekly = audit.recompute(parts, prices, level)
            book = r["books"][arm][level]
            check(
                len(parts) == book["tickets"] and weekly == book["weekly"],
                "unexpected settlement",
            )
            audit.near(net, book["net"])
            audit.near(dd, book["drawdown_pct"])
            best = max(sorted(weekly), key=weekly.get, default=None)
            check(best == book["best_week"], "best-week discrepancy")
            rest = [z for z in parts if z["week"] != best]
            if rest:
                other, dd2, _ = audit.recompute(rest, prices, level)
                audit.near(other, book["without_best_week"])
                audit.near(dd2, book["excluded_best_week"]["drawdown_pct"])
            else:
                check(book["without_best_week"] is None, "unsupported exclusion")
            if level == "base":
                summary[arm] = {
                    "count": len(parts),
                    "before_cost_losses": sum(z["gross"] < 0 for z in parts),
                    "lost_to_cost": sum(
                        z["gross"] >= 0 and z["net"] <= 0 for z in parts
                    ),
                    "profitable": sum(z["net"] > 0 for z in parts),
                    "net": net,
                    "dd": dd,
                    "best_week": best,
                    "remaining": len(rest),
                    "ex_best": book["without_best_week"],
                    "cost": fsum(z["fee"] + z["slip"] for z in parts),
                }
    return summary


def diagnose():
    p, spec = ev.fit.validated()
    verified = ev.fit.read(ORIGINAL / "verified.json")

    def read(name):
        return ev.fit.read(ORIGINAL / name)

    evidence = {
        "source": verified["result"],
        "forecast_hash": store.digest(ORIGINAL / "forecasts.npz"),
        "execution": "none",
        "exploratory": True,
        "cutoffs_bp": spec["cuts_bp"],
    }
    for name, prefix in (("result", ""), ("boundary", "boundary-")):
        r = read(name + ".json")
        check(
            verified[name] == store.digest(ORIGINAL / (name + ".json"))
            and r["reconciled"]
            and not r["promotion"],
            "prior experiment not verified",
        )
        for file, key in (
            (prefix + "forecasts.npz", "forecast_sha"),
            (prefix + "tickets.jsonl", "tickets_sha"),
            (prefix + "choices.jsonl", "choices_sha"),
            ("protocol.json", "plan"),
            ("models/model.json", "model"),
            ("archives.json", "archive"),
        ):
            check(store.digest(ORIGINAL / file) == r[key], "previous results changed")
        evidence[name] = verify_book(ORIGINAL, p, r, prefix)
    torch = ev.fit.train.prepare()
    nets = ev.fit.nets(torch, spec)
    files = ev.fit.archives.inventory(p)
    scores = []
    for m in p["months"]:
        bars, tape = ev.fit.archives.read(p, files, m)
        origin, ix = ev.prior.offsets(p, m, len(bars))
        features, _ = ev.prior.old.data.features(
            bars, tape, ix - 1, spec["data"]["norm"], origin
        )
        scores.append(policy.outputs(torch, nets, features))
    pred = np.concatenate(scores, axis=1)
    gate = policy.decision_fields(pred, spec["cuts_bp"])
    with np.load(ORIGINAL / "forecasts.npz", allow_pickle=False) as data:
        for k, v in gate.items():
            check(np.array_equal(v, data[k]), "reproduced predictions differ")
        dates = data["timestamp"][::8]
        truth = data["swing_truth"].reshape(-1, 8)
    trace = [
        json.loads(line)
        for line in (ORIGINAL / "choices.jsonl").read_bytes().splitlines()
    ]
    check(
        np.array_equal(dates, [z["time"] for z in trace]), "decision timestamps differ"
    )
    med = policy.market(pred)
    weak = med < np.asarray(spec["cuts_bp"])[:, None]
    voted = gate["quality_votes"].reshape(-1, 8)
    check(
        np.array_equal(voted, [z["votes_by_coin"] for z in trace]),
        "missing member votes",
    )
    all_rows = np.ones(len(dates), bool)
    comparable = np.isin(dates // 3600000 % 24, [0, 12])
    summary = {}
    for label, sel in [
        ("all", all_rows),
        ("calibration_clock", comparable),
        ("at_entry", np.array([bool(z["flags"]["relay"]) for z in trace])),
    ]:
        summary[label] = {
            "clocks": int(sel.sum()),
            "weak_per_member": weak[:, sel].sum(1).tolist(),
            "market_consensus": int((weak[:, sel].sum(0) >= 2).sum()),
            "any_veto": int((voted[sel][:, policy.TARGETS] >= 2).any(1).sum()),
            "market_p25": np.quantile(med[:, sel], 0.25, axis=1).tolist(),
            "market_median": np.median(med[:, sel], axis=1).tolist(),
        }
    idx = np.array(
        [
            (i, z["flags"]["relay"][0])
            for i, z in enumerate(trace)
            if z["flags"]["relay"]
        ],
        int,
    )
    i, k = idx.T
    net = policy.cost.after_cost(truth[i, k])
    a = pred[:, i, k]
    check(
        (voted[i, k] < 2).all() and len(net) == evidence["result"]["relay"]["count"],
        "previous gate assumption changed",
    )
    evidence.update(
        shift=summary,
        negative_individual_votes=(a < 0).sum(1).tolist(),
        negative_majority=int(((a < 0).sum(0) >= 2).sum()),
        winners_with_negative_majority=int((((a < 0).sum(0) >= 2) & (net > 0)).sum()),
        cost_uncovered=int((net <= 0).sum()),
    )
    return evidence
