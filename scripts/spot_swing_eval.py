"""Blind replay: one locked candidate, four-hour controls and mechanical twelve-hour holds."""

from datetime import UTC, datetime

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_payoff_eval as old
from scripts import spot_swing_data as data
from scripts import spot_swing_economics as econ
from scripts import spot_swing_fit as fit
from scripts import spot_swing_model as model
from scripts import spot_tail_data as d

ROOT = fit.ROOT
check = store.require
archives = fit.archive
score = old.score
MINUTE = data.MINUTE


def build(torch, spec):
    _, control = fit.prior.validated()
    _, base = fit.prior.prior.validated()

    def members(info, module):
        return [
            module.model.load(
                torch, fit.base.parent.read_weights(module.OUT / r["file"], r["sha256"])
            )
            for r in info["members"]
        ]

    parent = (
        old.previous.build(torch, base),
        members(control, fit.prior),
        control["data"]["norm"],
        control["calibration"],
    )
    return parent, members(spec, fit), spec["data"]["norm"], spec["calibration"]


def forecast(torch, state, bars, tape, idx, origin):
    parent, nets, norm, cal = state
    v = old.forecast(torch, parent, bars, tape, idx, origin)
    x, s = data.features(bars, tape, idx, norm, origin)
    raw = model.adjust(fit.forecast(torch, nets, x, s), s, cal)
    pick, net, margin = model.rank(v, raw)
    v.update({"swing_" + k: row for k, row in raw.items()})
    v.update(swing_net=net, swing_margin=margin, swing_pick=pick)
    check(
        all(
            a.ndim == 1 and len(a) == len(idx) * 8 and np.isfinite(a).all()
            for a in v.values()
        ),
        "bad forecasts",
    )
    return v


def origin_of(p, panel, unit):
    key = unit + "-01" if panel == "cross" else p["days"][0]
    return int(datetime.fromisoformat(key).replace(tzinfo=UTC).timestamp()) * 1000


def units(p, panel):
    check(panel in ("cross", "recent"), "not a locked panel")
    return p["months"] if panel == "cross" else [p["days"][-1]]


def batch(torch, state, p, panel, unit, bars, tape):
    idx = data.grid(bars, tape, panel)
    start = origin_of(p, panel, unit)
    stamps = start + (idx + 1) * MINUTE
    v = forecast(torch, state, bars, tape, idx, start)
    prefix = []
    for j in sorted({0, len(idx) // 2, len(idx) - 1}):
        cut = idx[j] + 1
        truncated = forecast(
            torch, state, bars[:cut], tape[:cut], idx[j : j + 1], start
        )
        diff = old.control._compare(
            truncated, {k: q[8 * j : 8 * j + 8] for k, q in v.items()}, unit + " prefix"
        )
        prefix.append({"time": int(stamps[j]), "max_abs_error": max(diff.values())})
    # The outcome arrays enter only after all forecasts and vetoes have been produced.
    y, adverse, drop, env = old.dataset.labeled(bars, idx)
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
    for u in units(p, panel):
        prices = archives.independent_closes(p, panel, files, u)
        start = origin_of(p, panel, u)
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


def four(batch):
    stamps, paths, rows, arms = batch
    return stamps, paths[:, :241], rows, arms


def compare(p, panel, batches, coverage, prior):
    check(list(batches) == units(p, panel), "changed sample roster")
    monthly = {}
    for unit, item in batches.items():
        stamps, paths, v, _ = item
        monthly[unit] = {
            "coverage": coverage[unit],
            "metrics": econ.metrics(v, prior, stamps),
            "long": econ.long_books(stamps, paths, v, p["assets"])[0],
            "short": score.analyze(four(item), p["assets"]),
        }
    combined = score.ev.pool(list(batches.values()))
    stamps, paths, v, _ = combined
    short = four(combined)
    controls = score.analyze(short, p["assets"])
    score.fe.reconcile({k: r["short"] for k, r in monthly.items()}, controls, p["arms"])
    short_journal = [t for a in p["arms"] for t in score.tickets(short, p["assets"], a)]
    old.previous.verify.verify_tickets({"total": controls}, v, short_journal, p)
    books = econ.short_books(stamps, paths, v, controls)
    old.previous.verify_weeks(short_journal, books)
    long, long_journal = econ.long_books(stamps, paths, v, p["assets"])
    for a in p["long_arms"]:
        for level in econ.LEVELS:
            for group in ("book", "basket"):
                for k in ("gross", "fee", "slip", "net", "tickets", "wins"):
                    subtotal = sum(
                        row["long"][a][level][group][k] for row in monthly.values()
                    )
                    check(
                        abs(subtotal - long[a][level][group][k]) < 1e-7,
                        "long monthly discrepancy",
                    )
    stats = econ.metrics(v, prior, stamps)
    verdict = econ.verdict(panel, monthly, long, books, stats)
    # Isolate timing from symbol selection: settle the identical entry dates and assets after four hours.
    same = {}
    mask = econ.decisions(v, stamps)["swing"]
    for level, slip in econ.LEVELS.items():
        same[level] = econ.legacy.ledger(stamps, paths[:, :241], mask, slip)[0]
    result = {
        "panel": panel,
        "metrics": stats,
        "short": books,
        "long": long,
        "same_entry_4h": same,
        "monthly": monthly,
        "verdict": verdict,
        "execution": "none",
        "promotion": False,
    }
    return result, v, {"short": short_journal, "long": long_journal}


def binding(panel):
    return {
        "protocol": fit.LOCK,
        "seal": store.digest(ROOT / "sealed.json"),
        "model": store.digest(fit.OUT / "model.json"),
        "panel": panel,
        "archives": store.digest(ROOT / ("archives-" + panel + ".json")),
    }


def journal_bytes(rows):
    return b"".join(store.encode(row) + b"\n" for row in rows)


def evaluate(panel):
    import torch

    p, spec = fit.validated()
    files = archives.inventory(p, panel)
    out = ROOT / panel
    check(
        tuple(p["long_arms"]) == econ.LONG
        and score.LEVELS == econ.LEVELS
        and (score.books.CAPITAL, score.books.TICKET, score.books.FEE)
        == (400, 25, 0.001),
        "cost or roster mismatch",
    )
    store.publish_file(out / "before.json", data=store.encode(binding(panel)))
    state = build(torch, spec)
    batches, coverage = {}, {}
    for unit in units(p, panel):
        d.arch.ds.yield_for_desk()
        bars, tape = archives.read(p, panel, files, unit)
        batches[unit], coverage[unit] = batch(torch, state, p, panel, unit, bars, tape)
        print("checked", unit, coverage[unit]["grid"], flush=True)
    result, v, journal = compare(p, panel, batches, coverage, spec["data"]["prior"])
    result["before"] = store.digest(out / "before.json")
    for key, rows in journal.items():
        raw = journal_bytes(rows)
        store.publish_file(out / (key + ".jsonl"), data=raw)
        result[key + "_sha"] = store.sha(raw)
    result["forecasts"] = fit.base.export.publish_npz(out / "forecasts.npz", v)
    store.publish_file(out / "result.json", data=store.encode(result))
    print(
        "evaluated",
        panel,
        result["metrics"]["traded"],
        result["verdict"]["passed"],
        flush=True,
    )


def recheck(panel):
    p, spec = fit.validated()
    out = ROOT / panel
    files = archives.inventory(p, panel)
    r = d.read(out / "result.json")
    check(
        binding(panel) == d.read(out / "before.json")
        and store.digest(out / "before.json") == r["before"]
        and store.digest(out / "forecasts.npz") == r["forecasts"],
        "receipt mismatch",
    )
    with np.load(out / "forecasts.npz", allow_pickle=False) as f:
        v = {k: f[k] for k in f}
    batches = reconstruct(p, panel, files, v, r["monthly"])
    result, _, journal = compare(
        p,
        panel,
        batches,
        {k: q["coverage"] for k, q in r["monthly"].items()},
        spec["data"]["prior"],
    )
    for key, rows in journal.items():
        check(
            store.sha(journal_bytes(rows))
            == r[key + "_sha"]
            == store.digest(out / (key + ".jsonl")),
            "ticket mismatch",
        )
    for key, value in result.items():
        check(
            store.encode(value) == store.encode(r[key]),
            "reconciliation mismatch " + key,
        )
    return p, r, files
