"""Locked predictions, chronological replay, and independent settlement of the spot study."""

import numpy as np

from scripts import spot_anchor_fit as fit
from scripts import spot_anchor_policy as policy
from scripts import spot_model_store as store
from scripts import spot_swing_eval as old
from scripts import spot_tail_data as d

ROOT = fit.ROOT
check = store.require
archives = fit.archive
data = old.data
MINUTE = 60000


def build(torch, spec):
    _, parent = fit.prior.validated()
    check(parent["data"] == spec["data"], "parent data drift")
    nets = [
        fit.model.load(
            torch, fit.base.parent.read_weights(fit.OUT / r["file"], r["sha256"])
        )
        for r in spec["members"]
    ]
    return old.build(torch, parent), nets, spec["data"]["norm"], spec["calibration"]


def forecast(torch, state, bars, tape, idx, start):
    previous, nets, norm, cal = state
    v = old.forecast(torch, previous, bars, tape, idx, start)
    x, s = data.features(bars, tape, idx, norm, start)
    raw = fit.model.adjust(fit.forecast(torch, nets, x, s), s, cal)
    v.update({"anchor_" + k: q for k, q in raw.items()})
    check(
        all(
            a.ndim == 1 and len(a) == len(idx) * 8 and np.isfinite(a).all()
            for a in v.values()
        ),
        "bad forecasts",
    )
    return v


def batch(torch, state, p, panel, unit, bars, tape):
    idx = data.grid(bars, tape, panel)
    start = old.origin_of(p, panel, unit)
    stamps = start + (idx + 1) * MINUTE
    v = forecast(torch, state, bars, tape, idx, start)
    prefix = []
    for j in sorted({0, len(idx) // 2, len(idx) - 1}):
        cut = idx[j] + 1
        truncated = forecast(
            torch, state, bars[:cut], tape[:cut], idx[j : j + 1], start
        )
        diff = old.old.control._compare(
            truncated, {k: q[8 * j : 8 * j + 8] for k, q in v.items()}, unit + " prefix"
        )
        prefix.append({"time": int(stamps[j]), "max_abs_error": max(diff.values())})
    # The outcome arrays enter only after all feature-based forecasts have been produced.
    y, adverse, drop, env = old.old.dataset.labeled(bars, idx)
    future, worst, down, regime = data.labels(bars, idx)
    v.update(
        truth=y,
        observed_adverse=adverse,
        drop=drop,
        environment=env,
        timestamp=stamps.repeat(8),
        swing_truth=future,
        swing_adverse=worst,
        swing_drop=down,
        swing_environment=regime,
    )
    paths = bars[idx[:, None] + np.arange(1, 722)]
    return (stamps, paths, v, tuple(p["arms"])), {
        "coverage": 1.0,
        "grid": len(idx),
        "prefix": prefix,
        "first": int(stamps[0]),
        "last": int(stamps[-1]),
    }


def reconstruct(p, panel, files, v, monthly):
    """Rebuild UTC clocks and prices from ZIP columns rather than model inputs."""
    offset = 0
    batches = {}
    for u in old.units(p, panel):
        prices = archives.independent_closes(p, files, u)
        start = old.origin_of(p, panel, u)
        offsets = np.arange(
            4560 if panel == "cross" else 5760, len(prices) - 720, 240, dtype=np.int64
        )
        stamps = start + offsets * MINUTE
        paths = prices[offsets[:, None] + np.arange(721)]
        stop = offset + 8 * len(offsets)
        rows = {k: q[offset:stop] for k, q in v.items()}
        info = monthly[u]["coverage"]
        check(
            info["grid"] == len(stamps)
            and info["first"] == int(stamps[0])
            and info["last"] == int(stamps[-1])
            and [q["time"] for q in info["prefix"]]
            == [int(stamps[j]) for j in sorted({0, len(stamps) // 2, len(stamps) - 1})]
            and np.array_equal(rows["timestamp"], stamps.repeat(8)),
            "independent timestamps",
        )
        # Outcome and market labels are audited even when the candidate stays in cash.
        for key, path in (("swing_", paths), ("", paths[:, :241])):
            gross = (1e4 * (path[:, -1] / path[:, 0] - 1)).ravel()
            adverse = (1e4 * (1 - path.min(1) / path[:, 0])).ravel()
            check(
                np.array_equal(
                    rows[key + "environment"], data.previous.environment(gross)
                )
                and np.all(
                    np.abs(adverse[(adverse >= 50) != rows[key + "drop"]] - 50) < 1e-7
                ),
                "label drift",
            )
        batches[u] = (stamps, paths, rows, tuple(p["arms"]))
        offset = stop
    check(all(len(a) == offset for a in v.values()), "extra forecasts")
    return batches


def compare(p, batches, coverage, prior):
    # Keep the entire frozen four-hour and twelve-hour comparison, including the original gates.
    check(
        tuple(p["challengers"]) == policy.ARMS and p["primary"] == "adaptive",
        "roster drift",
    )
    parent, v, journals = old.compare(p, "cross", batches, coverage, prior)
    stamps = np.concatenate([q[0] for q in batches.values()])
    paths = np.concatenate([q[1] for q in batches.values()])
    raw = v["anchor_pred"].reshape(-1, 8)
    check(
        np.allclose(
            raw[:, policy.TARGETS].mean(1), v["anchor_common"][::8], atol=0.001, rtol=0
        ),
        "unbalanced relative return",
    )
    debit, counts = policy.history_check(stamps, raw, paths)
    penalties = {"static": np.zeros_like(debit), "adaptive": debit}
    arms, monthly = {}, {}
    journals["challengers"] = []
    for name, values in penalties.items():
        result, tickets = policy.measure(stamps, paths, v, values, p["assets"], prior)
        arms[name] = result
        journals["challengers"].extend({**row, "arm": name} for row in tickets)
    clock = []
    start = 0
    for u, (t, path, q, _) in batches.items():
        stop = start + len(t)
        monthly[u] = {}
        for name, values in penalties.items():
            part, _ = policy.measure(t, path, q, values[start:stop], p["assets"], prior)
            monthly[u][name] = part
        clock.extend(
            {"time": int(time), "completed": int(n), "discount_bp": float(z)}
            for time, n, z in zip(t, counts[start:stop], debit[start:stop], strict=True)
        )
        start = stop
    journals["feedback"] = clock
    for name in arms:
        for level in policy.economics.LEVELS:
            for group in ("book", "basket", "same_entry_4h"):
                for k in ("gross", "fee", "slip", "net", "tickets", "wins"):
                    expected = sum(
                        row[name]["books"][level][group][k] for row in monthly.values()
                    )
                    check(
                        abs(expected - arms[name]["books"][level][group][k]) < 1e-7,
                        "monthly mismatch " + name,
                    )
    verdict = policy.verdict(parent, monthly, arms)
    return (
        {
            "baseline": parent,
            "challengers": arms,
            "monthly": monthly,
            "verdict": verdict,
            "execution": "none",
            "promotion": False,
        },
        v,
        journals,
    )


def binding():
    return {
        "protocol": fit.LOCK,
        "model": store.digest(fit.OUT / "model.json"),
        "seal": store.digest(ROOT / "sealed.json"),
        "archive": store.digest(ROOT / "archives.json"),
    }


def evaluate():
    import torch

    p, spec = fit.validated()
    files = archives.inventory(p)
    check(
        tuple(p["long_arms"]) == old.econ.LONG
        and old.score.LEVELS == old.econ.LEVELS
        and (old.score.books.CAPITAL, old.score.books.TICKET, old.score.books.FEE)
        == (400, 25, 0.001),
        "economics drift",
    )
    store.publish_file(ROOT / "before.json", data=store.encode(binding()))
    state = build(torch, spec)
    batches, coverage = {}, {}
    for u in p["months"]:
        d.arch.ds.yield_for_desk()
        bars, tape = archives.read(p, files, u)
        batches[u], coverage[u] = batch(torch, state, p, "cross", u, bars, tape)
        print("priced", u, coverage[u]["grid"], flush=True)
    r, v, journals = compare(p, batches, coverage, spec["data"]["prior"])
    r["before"] = store.digest(ROOT / "before.json")
    for key, rows in journals.items():
        raw = old.journal_bytes(rows)
        store.publish_file(ROOT / (key + ".jsonl"), data=raw)
        r[key + "_sha"] = store.sha(raw)
    r["forecasts"] = fit.base.export.publish_npz(ROOT / "forecasts.npz", v)
    store.publish_file(ROOT / "result.json", data=store.encode(r))
    print(
        "assessment",
        r["verdict"]["passed"],
        r["challengers"]["adaptive"]["metrics"]["traded"],
        flush=True,
    )


def recheck():
    p, spec = fit.validated()
    files = archives.inventory(p)
    r = d.read(ROOT / "result.json")
    check(
        binding() == d.read(ROOT / "before.json")
        and store.digest(ROOT / "before.json") == r["before"]
        and store.digest(ROOT / "forecasts.npz") == r["forecasts"],
        "changed receipt",
    )
    with np.load(ROOT / "forecasts.npz", allow_pickle=False) as f:
        v = {k: f[k] for k in f}
    prior = r["baseline"]["monthly"]
    batches = reconstruct(p, "cross", files, v, prior)
    new, _, journals = compare(
        p, batches, {k: q["coverage"] for k, q in prior.items()}, spec["data"]["prior"]
    )
    for k, rows in journals.items():
        check(
            store.sha(old.journal_bytes(rows))
            == r[k + "_sha"]
            == store.digest(ROOT / (k + ".jsonl")),
            "ticket ledger mismatch",
        )
    for k, value in new.items():
        check(store.encode(value) == store.encode(r[k]), "replay mismatch " + k)
    return p, r, files
