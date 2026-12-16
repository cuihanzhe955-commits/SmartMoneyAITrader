"""Locked predictions, chronological replay, and independent settlement of the spot study."""

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_peer_eval as reference
from scripts import spot_swing_eval as old
from scripts import spot_tail_data as d
from scripts import spot_tide_fit as fit
from scripts import spot_tide_policy as policy

ROOT = fit.ROOT
check = store.require
archives = fit.archive
data = old.data
MINUTE = 60000


def build(torch, spec):
    _, parent = fit.prior.validated()
    check(parent["data"] == spec["data"], "training panel drift")
    nets = [
        fit.model.load(
            torch, fit.base.parent.read_weights(fit.OUT / r["file"], r["sha256"])
        )
        for r in spec["members"]
    ]
    return reference.build(torch, parent), nets, spec["data"]["norm"]


def forecast(torch, state, bars, tape, idx, start):
    controls, nets, norm = state
    v = reference.forecast(torch, controls, bars, tape, idx, start)
    x, _ = data.features(bars, tape, idx, norm, start)
    raw = fit.forecast(torch, nets, x)
    check(
        all(a.shape == (len(idx) * 8,) and np.isfinite(a).all() for a in raw.values()),
        "invalid forecasts",
    )
    return {**v, **{"tide_" + k: value for k, value in raw.items()}}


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


def reconstruct(p, panel, files, v, monthly, day_prices=None):
    """Rebuild UTC clocks and prices from ZIP columns rather than model inputs."""
    offset = 0
    batches = {}
    for u in old.units(p, panel):
        prices = (
            archives.independent_closes(p, files, u) if panel == "cross" else day_prices
        )
        check(panel == "cross" or prices.shape == (7200, 8), "day length")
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
                and np.allclose(
                    rows["swing_truth" if key else "truth"], gross, atol=1e-7, rtol=0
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


def compare(p, batches, coverage, prior, prior_up):
    check(
        p["primary"] == "tide"
        and tuple(p["challengers"])
        == ("static", "adaptive", "peer", "direction", "tide"),
        "unexpected model roster",
    )
    frozen = {**p, "primary": "peer", "challengers": ["static", "adaptive", "peer"]}
    r, v, journals = reference.compare(frozen, batches, coverage, prior)
    stamps = np.concatenate([item[0] for item in batches.values()])
    paths = np.concatenate([item[1] for item in batches.values()])
    old_debit = np.array([row["discount_bp"] for row in journals["feedback"]])
    debit, counts = policy.anchor.history_check(
        stamps, v["tide_pred"].reshape(-1, 8), paths
    )
    direct, arm, dlog, log, new_trace = policy.measure(
        stamps, paths, v, debit, p["assets"], prior
    )
    r["funnel"] = {
        "peer": policy.funnel.summarize(v, stamps, old_debit),
        "tide": new_trace,
    }
    r["market"] = policy.market_metrics(v, old_debit, debit, prior_up)
    r["challengers"].update(direction=direct, tide=arm)
    r["attribution"] = {
        lvl: policy.attribution(journals["peer"], log, lvl) for lvl in policy.LEVELS
    }
    r["new_prediction"] = fit.model.assess(
        {k.removeprefix("tide_"): val for k, val in v.items() if k.startswith("tide_")},
        (None, None, v["swing_truth"]),
    )
    journals.update(
        direction=dlog,
        tide=log,
        tide_feedback=[
            {"time": int(ts), "discount_bp": float(value), "completed": int(n)}
            for ts, value, n in zip(stamps, debit, counts, strict=True)
        ],
    )
    cursor = 0
    for month, (t, path, q, _) in batches.items():
        cut = cursor + len(t)
        a, b, _, _, _ = policy.measure(
            t, path, q, debit[cursor:cut], p["assets"], prior
        )
        r["monthly"][month].update(direction=a, tide=b)
        cursor = cut
    check(cursor == len(stamps), "incomplete monthly comparison")
    for level in policy.LEVELS:
        for name in ("direction", "tide"):
            for group in ("book", "basket", "same_entry_4h"):
                for key in ("gross", "fee", "slip", "net", "tickets", "wins"):
                    total = sum(
                        m[name]["books"][level][group][key]
                        for m in r["monthly"].values()
                    )
                    check(
                        abs(total - r["challengers"][name]["books"][level][group][key])
                        < 1e-7,
                        "monthly comparison",
                    )
    r["peer_verdict"] = r["verdict"]
    r["verdict"] = policy.verdict(r)
    return r, v, journals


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
    r, v, journals = compare(
        p, batches, coverage, spec["data"]["prior"], spec["market_up_prior"]
    )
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
        r["challengers"]["tide"]["metrics"]["traded"],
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
        p,
        batches,
        {k: q["coverage"] for k, q in prior.items()},
        spec["data"]["prior"],
        spec["market_up_prior"],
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
