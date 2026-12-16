"""Reconcile the last experiment from stored forecasts and tick-by-tick choices, not a new validation."""

import json
from math import fsum
from pathlib import Path

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_spread_eval as base

ROOT = Path("artifacts/dec16-relay-v1")
ORIGINAL = base.ROOT
check = store.require


def diagnose():
    r = base.read(ORIGINAL / "result.json")
    doc = base.read(ORIGINAL / "verified.json")
    check(
        doc["result"] == store.digest(ORIGINAL / "result.json")
        and doc["verified"]
        and r["reconciled"],
        "parent result",
    )
    for key, path in [
        ("forecast", "forecasts.npz"),
        ("tickets", "tickets.jsonl"),
        ("choices", "choices.jsonl"),
    ]:
        check(
            store.digest(ORIGINAL / path) == r[key + "_sha"], "previous evidence drift"
        )
    with np.load(ORIGINAL / "forecasts.npz", allow_pickle=False) as source:
        v = {k: source[k] for k in source}
    t = v["timestamp"][::8]
    check(np.array_equal(t.repeat(8), v["timestamp"]), "clock")
    targets = base.policy.model.TARGETS
    truth = v["swing_truth"].reshape(-1, 8)[:, targets]
    # Replay the previously frozen debit directly from realised returns, no surrogate price bars.
    history = (t // 3600000 % 24 == 4) | (t // 3600000 % 24 == 16)

    def debit(name):
        raw = v[name + "_pred"].reshape(-1, 8)
        errors = np.clip((raw[:, targets] - truth).mean(1), -300, 300)
        d = []
        for now in t:
            past = history & (t >= now - 28 * 86400000) & (t + 721 * 60000 <= now)
            d.append(float(np.clip(errors[past].sum() / (past.sum() + 14), 0, 100)))
        return raw - np.array(d)[:, None]

    a, b, c = map(debit, ("anchor", "tide", "spread"))
    use, _, _ = base.clock.route(t, a[:, targets], b[:, targets], truth)
    router = np.where(use[:, None], b, a)
    signals = base.policy.positions(
        t, {"peer": a, "tide": b, "router": router, "spread": 0.5 * (router + c)}, v
    )
    trace = list(
        map(json.loads, (ORIGINAL / "choices.jsonl").read_bytes().splitlines())
    )
    for i, z in enumerate(trace):
        check(
            z["time"] == int(t[i])
            and all(
                z["flags"][k] == np.flatnonzero(s[0][i]).tolist()
                for k, s in signals.items()
            ),
            "decision mismatch",
        )
    check(len(trace) == len(t) == r["decisions"], "history count")
    journal = list(
        map(json.loads, (ORIGINAL / "tickets.jsonl").read_bytes().splitlines())
    )
    out = {}
    for arm, (flag, allowed, _, _) in signals.items():
        log = [z for z in journal if z["level"] == "base" and z["arm"] == arm]
        check(
            [(z["time"], z["index"]) for z in log]
            == [(int(t[i]), int(j)) for i, j in np.argwhere(flag)],
            "ticket mismatch",
        )
        out[arm] = {
            "allowed": int(allowed.sum()),
            "opportunities": int(allowed.any(1).sum()),
            "trades": len(log),
            "weeks": len({z["week"] for z in log}),
            "single_net": fsum(z["net"] for z in log if z["options"] == 1),
            "multi_net": fsum(z["net"] for z in log if z["options"] > 1),
        }
    rf = signals["router"][0]
    sa = signals["spread_raw"][1]
    still = rf.any(1) & sa.any(1)
    removed = int((rf.any(1) & ~sa.any(1)).sum())
    rank = v["spread_relative"].reshape(-1, 8) - 300 * v["spread_tail"].reshape(-1, 8)
    choices = {}
    for key in ("peer", "router"):
        parent, allowed = signals[key][:2]
        swapped = base.policy.schedule(t, allowed, rank, np.ones_like(allowed))
        check(np.array_equal(swapped.any(1), parent.any(1)), "changed original times")
        choices[key] = int((swapped & ~parent).sum())
    check(int(still.sum()) + removed == int(rf.sum()), "funnel")
    return {
        "source": doc["result"],
        "forecast_hash": r["forecast_sha"],
        "decisions": len(t),
        "previous": out,
        "router_trade_times_without_candidate_after_blend": removed,
        "router_times_kept_after_blend": int(still.sum()),
        "router_times_with_same_eligible_coin": int((rf & sa).sum()),
        "spread_only_opportunities": int(
            (sa.any(1) & ~signals["router"][1].any(1)).sum()
        ),
        "change_if_ranking_alone": choices,
        "exploratory": True,
        "execution": "none",
    }


if __name__ == "__main__":
    report = diagnose()
    store.publish_file(ROOT / "diagnosis.json", data=store.encode(report))
    print(json.dumps(report))
