"""One closed spot cohort, four-hour decisions, no overlap. Independent price replay."""

from datetime import UTC, datetime
from math import fsum

import numpy as np

from artifacts.dec16_paced_v1 import eval as old
from scripts import spot_clock_router as clock
from scripts import spot_model_store as store
from scripts import spot_relay_fit as fit
from scripts import spot_relay_policy as policy
from scripts import spot_spread_eval as controls

ROOT = fit.ROOT
MINUTE = 60000
check = store.require
read = fit.read


def build(torch, spec):
    _, prev, _ = fit.parent()
    check(prev["data"] == spec["data"], "cohort normalization or split drift")
    return controls.build(torch, prev), fit.nets(torch, spec), spec["data"]["norm"]


def offsets(p, unit, length):
    if unit == "recent":
        start = p["recent_start_ms"]
        check(length == 7200 and start == fit.day.START, "wrong recent window")
        stamps = np.array(
            [
                int(datetime.fromisoformat(x).timestamp()) * 1000
                for x in p["recent_decisions_utc"]
            ],
            dtype=np.int64,
        )
        indices = (stamps - start) // MINUTE
        check(
            indices.tolist() == [6479]
            and np.array_equal(stamps, start + indices * MINUTE),
            "unseen clock mismatch",
        )
    else:
        check(unit in p["months"], "undeclared month")
        start = old.old.origin_of(p, "cross", unit)
        indices = np.arange(4560, length - 720, 240, dtype=np.int64)
    check(
        len(indices) > 0 and indices[0] > 4320 and indices[-1] + 720 < length,
        "incomplete price paths",
    )
    return start, indices


def forward(torch, state, bars, tape, idx, start):
    original, nets, norm = state
    output = controls.forward(torch, original, bars, tape, idx, start)
    x, _ = old.data.features(bars, tape, idx, norm, start)
    new = fit.predict(torch, nets, x)
    output.update({"relay_" + k: new[k] for k in ("relative", "tail")})
    check(
        all(
            a.shape == (len(idx) * 8,) and np.isfinite(a).all() for a in output.values()
        ),
        "incomplete signal group",
    )
    return output


def batch(torch, state, p, unit, bars, tape):
    check(
        bars.ndim == 2
        and bars.shape[1] == 8
        and tape.shape == (*bars.shape, 3)
        and np.isfinite(bars).all()
        and np.isfinite(tape).all()
        and (bars > 0).all(),
        "missing panel",
    )
    start, ix = offsets(p, unit, len(bars))
    idx = ix - 1
    if unit != "recent":
        check(
            np.array_equal(idx, old.data.grid(bars, tape, "cross")),
            "wrong monthly grid",
        )
    t = start + ix * MINUTE
    v = forward(torch, state, bars, tape, idx, start)
    for j in sorted({0, len(t) // 2, len(t) - 1}):
        test = forward(
            torch, state, bars[: ix[j]], tape[: ix[j]], idx[j : j + 1], start
        )
        old.old.old.control._compare(
            test,
            {k: z[j * 8 : j * 8 + 8] for k, z in v.items()},
            "relay prefix " + unit,
        )
    paths = bars[ix[:, None] + np.arange(721)]
    # Outcome data is attached only after forecasting and prefix checks.
    v.update(timestamp=t.repeat(8), swing_truth=old.data.labels(bars, idx)[0])
    return t, paths, v


combine = controls.combine


def price_replay(p, unit, prices):
    start, ix = offsets(p, unit, len(prices))
    check(
        prices.shape[1] == 8 and np.isfinite(prices).all() and (prices > 0).all(),
        "bad reference price",
    )
    t = start + ix * MINUTE
    return t, prices[ix[:, None] + np.arange(721)]


def compare(p, bundle, reference, *, start=0):
    t, paths, v = bundle
    st, p2 = reference
    check(
        np.array_equal(st, t)
        and np.array_equal(paths, p2)
        and np.array_equal(t.repeat(8), v["timestamp"]),
        "price or timestamp disagreement",
    )
    check(
        np.allclose(
            (1e4 * (p2[:, -1] / p2[:, 0] - 1)).ravel(),
            v["swing_truth"],
            rtol=0,
            atol=1e-7,
        ),
        "label disagreement",
    )
    first = policy.metrics(t, paths, v, p["assets"], start)
    again = policy.metrics(st, p2, v, p["assets"], start)
    check(store.encode(first) == store.encode(again), "ledger disagreement")
    book, log, trace = first
    # Also cut the actual labels off at the information boundary. Routing decisions
    # may use matured observations but must not depend on today's 12h outcome.
    for j in sorted({start, (len(t) + start) // 2, len(t) - 1}):
        partial = {k: row[: (j + 1) * 8].copy() for k, row in v.items()}
        pending = t[: j + 1] + 721 * MINUTE > t[j]
        masked = paths[: j + 1].copy()
        masked[pending, -1] = masked[pending, 0] * 1.5
        partial["swing_truth"][pending.repeat(8)] = 5000
        predictions, choices, _, _ = policy.matured(t[: j + 1], masked, partial)
        options = policy.positions(t[: j + 1], predictions, partial)
        check(
            bool(choices[-1]) == trace[j - start]["new"]
            and all(
                np.flatnonzero(z[0][-1]).tolist() == trace[j - start]["flags"][k]
                for k, z in options.items()
            ),
            "future label changed selection",
        )
    return book, log, trace


def scores(p, book, log, trace, t, paths):
    months = {}
    for unit in p["months"]:
        within = np.array(
            [
                datetime.fromtimestamp(int(k) / 1000, UTC).strftime("%Y-%m") == unit
                for k in t
            ]
        )
        check(within.any(), "empty month")
        month = {"decisions": int(within.sum())}
        for arm in policy.NAMES:
            flags = np.zeros((int(within.sum()), 8), dtype=bool)
            for i, j in enumerate(np.flatnonzero(within)):
                flags[i, trace[j]["flags"][arm]] = True
            month[arm] = {
                level: clock.accounting(t[within], paths[within], flags, level)[0]
                for level in ("base", "stress")
            }
        months[unit] = month
    for arm in policy.NAMES:
        for level in ("base", "stress"):
            b = book[arm]["books"][level]
            for field in ("tickets", "wins", "net", "gross", "slip", "fee"):
                check(
                    abs(fsum(m[arm][level][field] for m in months.values()) - b[field])
                    < 1e-7,
                    "monthly total",
                )
            rows = [z for z in log if z["level"] == level and z["arm"] == arm]
            check(
                len(rows) == b["tickets"]
                and abs(fsum(z["net"] for z in rows) - b["net"]) < 1e-7,
                "journal total",
            )
    check(
        p["comparison"] == "peer"
        and p["primary"] == "relay"
        and tuple(p["controls"]) == policy.NAMES[:-1],
        "changed comparison",
    )
    failed = []
    arm = p["primary"]
    candidate = book[arm]
    baseline = book["router"]
    if (
        candidate["direction"] <= baseline["direction"]
        or candidate["mae_bp"] >= baseline["mae_bp"]
    ):
        failed.append("forecast")
    if candidate["books"]["base"]["tickets"] <= baseline["books"]["base"]["tickets"]:
        failed.append("coverage")
    paired = {}
    check(
        candidate["books"]["base"]["tickets"]
        == book["peer"]["books"]["base"]["tickets"],
        "changed activity",
    )
    if candidate["changed"] == 0:
        failed.append("no_changed_selections")
    for level in ("base", "stress"):
        b = candidate["books"][level]
        if (
            b["net"] <= 0
            or b["drawdown_pct"] > 2
            or (b["without_best_week"] or 0) <= 0
            or len(b["weekly"]) < 12
        ):
            failed.append(level + ":net_drawdown_weeks")
        if any(b["net"] <= book[k]["books"][level]["net"] for k in p["controls"]):
            failed.append(level + ":controls")
        for m, z in months.items():
            a = z[arm][level]
            if a["tickets"] < 30 or a["net"] <= 0 or a["drawdown_pct"] > 2:
                failed.append(level + ":" + m)
        paired[level] = {}
        for key in ("peer", "rank_only"):
            ref = book[key]["books"][level]
            check(set(ref["weekly"]) == set(b["weekly"]), "mismatched exposure weeks")
            delta = {w: val - ref["weekly"][w] for w, val in b["weekly"].items()}
            gain = fsum(delta.values())
            after = gain - max(delta.values()) if len(delta) > 1 else None
            check(
                abs(gain - (b["net"] - ref["net"])) < 1e-7, "paired gain disagreement"
            )
            if (after or 0) <= 0:
                failed.append(level + ":" + key + ":gain_concentration")
            paired[level][key] = {
                "same_week": clock.aligned(b, ref),
                "gain": gain,
                "gain_without_strongest_week": after,
                "changed_weeks": sum(abs(z) > 1e-10 for z in delta.values()),
            }
    return months, paired, sorted(failed)


def retained():
    p, spec = fit.validated()
    meta = read(ROOT / "replicas.json")
    check(meta["model"] == store.digest(fit.OUT / "model.json"), "source not backed up")
    return p, spec, meta


def evaluate():
    torch = fit.train.prepare()
    p, spec, meta = retained()
    files = fit.archives.inventory(p)
    state = build(torch, spec)
    batches = []
    comparisons = []
    for m in p["months"]:
        bars, tape = fit.archives.read(p, files, m)
        group = batch(torch, state, p, m, bars, tape)
        reference = price_replay(p, m, fit.archives.independent_closes(p, files, m))
        batches.append(group)
        comparisons.append(reference)
        print("priced", m, len(group[0]), flush=True)
    t, paths, v = combine(batches)
    second = tuple(np.concatenate(z) for z in zip(*comparisons, strict=True))
    book, log, trace = compare(p, (t, paths, v), second)
    months, paired, failed = scores(p, book, log, trace, t, paths)
    return (
        {
            "books": book,
            "paired": paired,
            "months": months,
            "failed": failed,
            "screen_passed": not failed,
            "source": meta["receipt"],
            "execution": "none",
            "promotion": False,
            "decisions": len(t),
        },
        log,
        trace,
        v,
    )


def recent():
    torch = fit.train.prepare()
    p, spec, _ = retained()
    r = read(ROOT / "result.json")
    check(
        store.digest(ROOT / "forecasts.npz") == r["forecast_sha"]
        and store.digest(ROOT / "result.json")
        == read(ROOT / "verified.json")["result"],
        "monthly evidence changed",
    )
    with np.load(ROOT / "forecasts.npz", allow_pickle=False) as z:
        full = {k: z[k] for k in z}
    month = p["months"][-1]
    reference = price_replay(
        p, month, fit.archives.independent_closes(p, fit.archives.inventory(p), month)
    )
    matching = np.isin(full["timestamp"], reference[0])
    history = {k: value[matching] for k, value in full.items()}
    check(
        np.array_equal(history["timestamp"], reference[0].repeat(8)),
        "supplemental history alignment",
    )
    current = batch(torch, build(torch, spec), p, "recent", *fit.day.read(p))
    t, paths, v = combine([(*reference, history), current])
    independent = price_replay(p, "recent", fit.day.independent_closes(p))
    pair = tuple(np.concatenate(z) for z in zip(reference, independent, strict=True))
    book, log, trace = compare(p, (t, paths, v), pair, start=len(reference[0]))
    check(
        len(trace) == 1
        and all(z["books"]["base"]["tickets"] <= 1 for z in book.values()),
        "day clock",
    )
    return (
        {
            "books": book,
            "diagnostic_only": True,
            "execution": "none",
            "promotion": False,
            "decisions": 1,
        },
        log,
        trace,
        current[2],
    )
