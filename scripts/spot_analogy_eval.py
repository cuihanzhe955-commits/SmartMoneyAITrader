"""Explain frozen decisions with historical precedents. No training, policy changes or execution."""

from datetime import UTC, datetime

import numpy as np

from scripts import spot_analogy as memory
from scripts import spot_calibrated_confirmation as previous
from scripts import spot_model_store as store
from scripts import spot_tail_comparison as audit
from scripts import spot_tail_data as d
from scripts import spot_tail_incident as incident

check = store.require
ROOT = memory.ROOT


def brier(y, prob, flag):
    check(
        y.dtype == bool
        and flag.dtype == bool
        and prob.shape == flag.shape == y.shape
        and len(prob) > 0
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "invalid scores",
    )
    hit = int((flag & y).sum())
    return {
        "n": len(y),
        "events": int(y.sum()),
        "alerts": int(flag.sum()),
        "hit": hit,
        "false_alarms": int((flag & ~y).sum()),
        "missed": int((~flag & y).sum()),
        "recall": float(flag[y].mean()) if y.any() else None,
        "precision": float(y[flag].mean()) if flag.any() else None,
        "brier": float(np.mean((prob - y) ** 2)),
        "mean": float(prob.mean()),
        "observed": float(y.mean()),
    }


def week_interval(t, err):
    # Resample UTC entry weeks together across all six assets, diagnostics only.
    _, ix = np.unique([audit.week(i) for i in t], return_inverse=True)
    weight = np.bincount(ix)
    numerator = np.bincount(ix, weights=err)
    ids = np.random.default_rng(26101).integers(0, len(weight), (3000, len(weight)))
    means = numerator[ids].sum(1) / weight[ids].sum(1)
    return {
        "weeks": len(weight),
        "delta": float(err.mean()),
        "interval95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def example(a, labels, q, at, limit):
    neighbors = q["neighbor"][at]
    times = a["t"][neighbors]
    check(
        len(set((times // memory.DAY).tolist())) == memory.K, "same-day contamination"
    )

    def observation(k):
        i = int(neighbors[k])
        return {
            "date": datetime.fromtimestamp(int(a["t"][i]) / 1000, UTC).isoformat(),
            "symbol": labels[int(a["sym"][i])],
            "distance": float(q["distance"][at, k]),
            "max_adverse_bp": float(a["adverse"][i]),
            "gross_bp": float(a["gross"][i]),
        }

    return {
        "radius": float(q["radius"][at]),
        "radius_limit": limit,
        "unsupported": bool(q["radius"][at] > limit),
        "events": round(memory.K * q["frequency"][at]),
        "days": memory.K,
        "closest": [observation(k) for k in range(3)],
    }


def historical_case(a, limit, spec, calibrated, p):
    bars, tape, _ = incident.archives(previous.plan(), previous.OUT / "archives.json")
    end = (incident.TIME - d.arch.rd.start(incident.MONTH)) // 60_000 - 1
    x, _ = d.causal(
        bars[: end + 1], tape[: end + 1], np.array([end]), spec["data"]["norm"]
    )
    q = memory.query(a, x[7:8, 0, 6:], np.array([incident.TIME]))
    guess, uncertain, decision = memory.decision(
        np.array([calibrated["extreme"]]),
        q["frequency"],
        q["radius"],
        limit,
        np.array([calibrated["flag"]]),
    )
    summary = example(a, p["train_assets"], q, 0, limit)
    summary.update(
        {
            "probability": guess.item(),
            "unsupported": uncertain.item(),
            "decision": decision.item(),
            "not_scored": True,
        }
    )
    return summary


def queries(p, files, spec):
    xq, stamps = [], []
    for month in p["holdout"]:
        d.arch.ds.yield_for_desk()
        rows = [previous.read(files, s, month) for s in p["assets"]]
        bars, tape = (np.stack(items, axis=1) for items in zip(*rows, strict=True))
        idx = np.arange(1679, len(bars) - 241, 240)
        x, _ = d.causal(bars, tape, idx, spec["data"]["norm"])
        tradable = ~np.isin(np.arange(len(x)) % 8, [2, 4])
        xq.append(x[tradable, 0, 6:])
        stamps.append((d.arch.rd.start(month) + (idx + 1) * 60000).repeat(6))
    return np.concatenate(xq), np.concatenate(stamps)


def assess(t, paths, v, ref, analog, p, conflict, keep):
    support = v["eligible"]
    truth = v["observed_adverse"][support] >= 300 - 1e-9
    primary = v["tail_extreme"][support]
    old = v["tail_flag"].reshape(-1, 8)
    choice = np.zeros_like(v["tail_flag"])
    choice[support] = keep
    choice = choice.reshape(-1, 8)
    check(not (choice & ~old).any(), "invented trade")
    q3 = t >= d.arch.rd.start("2026-07")
    out = {}
    for name, mask in [("Q2", ~q3), ("Q3", q3), ("all", np.ones(len(t), dtype=bool))]:
        scope = mask.repeat(6)
        y = truth[scope]
        a, b = primary[scope], p[scope]
        r = {
            "primary": brier(y, a, a >= 0.25),
            "matched": brier(y, analog[scope], analog[scope] >= 0.25),
            "mixed": brier(y, b, b >= 0.25),
            "mixed_plus_novelty": brier(y, b, (b >= 0.25) | conflict[scope]),
            "unfamiliar": int(conflict[scope].sum()),
            "paired_brier": week_interval(
                t[mask].repeat(6), (y - b) ** 2 - (y - a) ** 2
            ),
        }
        for level, slip in audit.LEVELS.items():
            original, pnl = audit.ledger(t[mask], paths[mask], old[mask], slip)
            revised, other = audit.ledger(t[mask], paths[mask], choice[mask], slip)
            check(
                original == ref[name]["books"]["tail"][level],
                "independent reference changed",
            )
            r[level] = {
                "adjusted": revised,
                "effect": audit.paired(old[mask], choice[mask], pnl, other),
            }
        out[name] = r
    return out, choice


def run():
    a, settings = memory.ready()
    p, result, v, files = audit.load_result()
    reference = d.read(store.safe_path(audit.OUT / "independent.json"))
    check(
        reference["reconciled"]
        and reference["evidence"] == store.digest(audit.ROOT / "result.json"),
        "bad audit",
    )
    spec = d.read(d.OUT / "model.json")
    x, when = queries(p, files, spec)
    support = v["eligible"]
    check(np.array_equal(when, v["timestamp"][support]), "out-of-order query")
    q = memory.query(a, x, when)
    raw = v["tail_extreme"][support]
    selected = v["tail_flag"][support]
    limit = settings["radius"]
    blended, unfamiliar, kept = memory.decision(
        raw, q["frequency"], q["radius"], limit, selected
    )
    case = historical_case(a, limit, spec, result["known_incident"]["tail"], p)
    path_hash = memory.export.publish_npz(
        ROOT / "decisions.npz",
        {
            "t": when,
            "prior": raw,
            "blended": blended,
            "unfamiliar": unfamiliar,
            "primary": selected,
            "kept": kept,
            **q,
        },
    )
    t, paths = audit.paths(p, v, files)
    stats, choices = assess(
        t, paths, v, reference, q["frequency"], blended, unfamiliar, kept
    )
    examples = []
    assets = np.asarray(p["assets"])[np.flatnonzero(support) % 8]
    for j in np.flatnonzero(selected):
        info = example(a, p["train_assets"], q, j, limit)
        info.update(
            {
                "timestamp": int(when[j]),
                "asset": str(assets[j]),
                "network": float(raw[j]),
                "adjusted": float(blended[j]),
                "kept": bool(kept[j]),
            }
        )
        examples.append(info)
    quality = all(stats[k]["paired_brier"]["delta"] < 0 for k in ("Q2", "Q3"))
    outcome = all(
        stats[k][level]["effect"]["delta"] >= -1e-8
        for k in ("Q2", "Q3")
        for level in audit.LEVELS
    )
    result0 = {
        "test": stats,
        "code": store.digest(__file__),
        "parent": reference["evidence"],
        "prespecified": memory.LOCK,
        "library": settings,
        "known_case": case,
        "files": path_hash,
        "episodes": examples,
        "better_brier_both": quality,
        "no_lower_net_both": outcome,
        "changed": int((selected != kept).sum()),
        "entries": int(choices.sum()),
        "execution": "none",
        "promoted": False,
        "pnl_effect_inconclusive": bool(
            not kept.any() or np.array_equal(selected, kept)
        ),
    }
    store.publish_file(ROOT / "outcome.json", data=store.encode(result0))
    print(
        "analogy checked",
        len(when),
        int(kept.sum()),
        quality,
        outcome,
        "promoted=False",
    )


if __name__ == "__main__":
    run()
