"""Blind evaluation after the GPU ensemble and policy have been sealed. Offline only."""

import hashlib
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_confirmation as parent
from scripts import spot_calibrated_verify as verify
from scripts import spot_edge_eval as score
from scripts import spot_model_store as store
from scripts import spot_severity_archives as archives
from scripts import spot_severity_assess as assess
from scripts import spot_severity_control as control
from scripts import spot_severity_data as dataset
from scripts import spot_severity_fit as fit
from scripts import spot_severity_ledger as ledger
from scripts import spot_severity_model as model
from scripts import spot_tail_data as d
from scripts import spot_tail_roles as old

ROOT = fit.ROOT
check = store.require


def calibration_median(spec):
    """Absolute-forecast null model, from calibration only; bind exact target bytes."""
    p = d.plan()
    parts = []
    for m in p["calibrate"]:
        d.arch.ds.yield_for_desk()
        rows = [d.development(p, s, m) for s in p["train_assets"]]
        bars, tape = (np.stack(w, axis=1) for w in zip(*rows, strict=True))
        idx = dataset.eligible_grid(bars, tape, False)
        y, _ = d.pf.label(bars, idx)
        parts.append(y[~np.isin(np.arange(len(y)) % 8, [2, 4])])
    target = np.concatenate(parts)
    check(
        hashlib.sha256(np.ascontiguousarray(target).tobytes()).hexdigest()
        == spec["data"]["sha256"]["calibrate"][2],
        "absolute amplitude baseline saw other data",
    )
    return float(np.median(np.abs(target)))


def build(torch, spec):
    torch.set_num_threads(1)
    nets = [
        model.load(
            torch, fit.base.parent.read_weights(fit.OUT / r["file"], r["sha256"])
        )
        for r in spec["members"]
    ]
    return control.build(torch), nets, spec["data"]["norm"], spec["calibration"]


def forecast(torch, state, bars, tape, idx, start):
    """Use a past-only feature builder. Output is finalized before the label functions run."""
    baseline, nets, norm, cal = state
    v = control.forecast(torch, baseline, bars, tape, idx, origin_ms=start)
    x, s = dataset.features(bars, tape, idx, norm)
    check(np.array_equal(s, v["vol_scale"]), "historical scale drift")
    raw = fit.forecast(torch, nets, x, s)
    fresh = model.adjust(raw, s, cal)
    for k, val in fresh.items():
        v["fresh_" + k] = val
    flag, pred, net = model.select(
        v["roles_memory_flag"], v["old_pred"], fresh["pred"], fresh["extreme"]
    )
    v["joint_flag"], v["joint_pred"], v["joint_net"] = flag, pred, net
    v["joint_up"] = 0.5 * v["old_up"] + 0.5 * fresh["up"]
    v["joint_sd"] = 0.5 * v["old_sd"] + 0.5 * fresh["sd"]
    v["joint_loss"] = fresh["loss"]
    check(
        not {"truth", "drop", "observed_adverse", "environment", "timestamp"} & set(v),
        "premature truth",
    )
    return v


def month_batch(torch, state, panel, p, month, files):
    bars, tape = archives.read(p, files, panel, month)
    origin = d.arch.rd.start(month)
    idx = np.arange(1679, len(bars) - 241, 240)
    check(
        len(idx) > 0 and np.array_equal(idx, dataset.eligible_grid(bars, tape, False)),
        "incomplete grid",
    )
    stamps = origin + (idx + 1) * 60000
    v = forecast(torch, state, bars, tape, idx, origin)
    # Re-score the first, middle and last decision with all later prices removed.
    prefix = []
    for j in (0, len(idx) // 2, len(idx) - 1):
        stop = idx[j] + 1
        truncated = forecast(
            torch, state, bars[:stop], tape[:stop], idx[j : j + 1], origin
        )
        compared = control._compare(
            truncated,
            {k: row[j * 8 : j * 8 + 8] for k, row in v.items()},
            month + " past-only",
        )
        prefix.append(
            {"stamp": int(stamps[j]), "max_abs_error": max(compared.values())}
        )
    truth, draw, drop, env = dataset.labeled(bars, idx)
    paths = bars[idx[:, None] + np.arange(1, 242)]
    check(
        np.allclose(
            (paths[:, -1] / paths[:, 0] - 1).ravel() * 1e4, truth, atol=1e-8, rtol=0
        ),
        "entry clock drift",
    )
    v.update(
        timestamp=stamps.repeat(8),
        truth=truth,
        drop=drop,
        observed_adverse=draw,
        environment=env,
    )
    return (stamps, paths, v, tuple(p["arms"])), {
        "grid": len(idx),
        "eligible": int(v["eligible"].sum()),
        "coverage": 1.0,
        "first": int(stamps[0]),
        "last": int(stamps[-1]),
        "prefix": prefix,
    }


def incident(torch, state):
    """Counterfactual inference on an already investigated case, never part of scoring."""
    start = d.arch.rd.start("2026-11")
    ts = 1795449600000
    t = (ts - start) // 60000 - 1
    p = old.plan()
    files = old.inventory(p)
    rows = [parent.read(files, s, "2026-11") for s in p["assets"]]
    bars, tape = (np.stack(a, axis=1) for a in zip(*rows, strict=True))
    v = forecast(torch, state, bars[: t + 1], tape[: t + 1], np.array([t]), start)
    i = p["assets"].index("UNIUSDT")
    check(
        v["roles_memory_flag"][i] and v["old_flag"][i] and not v["tail_flag"][i],
        "old decision changed",
    )
    row = {k: val[i].item() for k, val in v.items()}
    return {
        "time": ts,
        "asset": "UNIUSDT",
        "row": row,
        "counted": False,
        "reasons": (["cost"] if row["joint_net"] <= 0 else [])
        + (["extreme"] if row["fresh_extreme"] >= 0.25 else []),
    }


def verify_weeks(rows, books):
    out = {arm: assess.weeks(rows, arm) for arm in books}
    for arm, stat in out.items():
        reference = books[arm]["base"]
        check(
            abs(sum(stat["weeks"].values()) - reference["net"]) < 1e-7,
            "week net mismatch",
        )
        expected = reference["without_best_week"]
        actual = stat["without_best_week"]
        check(
            (actual is None) == (expected is None)
            and abs((actual or 0) - (expected or 0)) < 1e-7,
            "best week removal drift",
        )
    return out


def panel_score(torch, state, p, spec, panel, median):
    out = ROOT / panel
    panel_info = p["panels"][panel]
    assets = panel_info["assets"]
    targets = [s for i, s in enumerate(assets) if i not in (2, 4)]
    config = {**p, "assets": assets, "targets": targets}
    files = archives.inventory(p, panel)
    evidence = {
        "protocol": fit.LOCK,
        "model": store.digest(fit.OUT / "model.json"),
        "seal": store.digest(ROOT / "sealed.json"),
        "archives": store.digest(ROOT / ("archives-" + panel + ".json")),
        "code": {
            Path(m.__file__).name: store.digest(m.__file__)
            for m in (assess, ledger, score, verify, control, model)
        },
        "evaluation": store.digest(__file__),
        "median": median,
    }
    store.publish_file(out / "before.json", data=store.encode(evidence))
    monthly, coverage, batches = {}, {}, []
    for m in panel_info["months"]:
        d.arch.ds.yield_for_desk()
        batch, c = month_batch(torch, state, panel, p, m, files)
        coverage[m] = c
        batches.append(batch)
        monthly[m] = score.analyze(batch, assets)
        print("priced", panel, m, c["grid"], flush=True)
    whole = score.ev.pool(batches)
    v = whole[2]
    total = score.analyze(whole, assets)
    score.fe.reconcile(monthly, total, p["arms"])
    journal = [r for a in p["arms"] for r in score.tickets(whole, assets, a)]
    audit = verify.verify_tickets({"total": total}, v, journal, config)
    check(list(monthly) == panel_info["months"], "missing months")
    risk = assess.diagnostics(v, spec["calibration"], median)
    attribution = {a: parent.attribution(journal, a) for a in p["arms"]}
    independent = ledger.reconcile(p, panel, files, v, total)
    weekly = verify_weeks(journal, independent["books"])
    verdict = assess.decision(monthly, total, coverage, risk, attribution)
    tickets = b"".join(store.encode(row) + b"\n" for row in journal)
    result = {
        "panel": panel,
        "before": store.digest(out / "before.json"),
        "tickets": store.sha(tickets),
        "total": total,
        "monthly": monthly,
        "coverage": coverage,
        "eligible": int(v["eligible"].sum()),
        "independent": independent,
        "ticket_totals": audit,
        "weeks": weekly,
        "risks": risk,
        "attribution": attribution,
        "verdict": verdict,
        "execution": "none",
        "promotion": False,
    }
    store.encode(result)
    store.publish_file(out / "tickets.jsonl", data=tickets)
    result["predictions"] = fit.base.export.publish_npz(out / "forecasts.npz", v)
    store.publish_file(out / "result.json", data=store.encode(result))
    print(
        "panel", panel, "tickets", len(journal), "passed", verdict["passed"], flush=True
    )
    return result


def main():
    import torch

    p, spec = fit.validated()
    check(
        score.books.CAPITAL == 400
        and score.books.TICKET == 25
        and score.books.FEE == 0.001
        and score.LEVELS == {"base": 0.0015, "stress": 0.003},
        "cost drift",
    )
    check(
        d.read(ROOT / "replicas.json")["model"] == store.digest(fit.OUT / "model.json"),
        "unreplicated model",
    )
    state = build(torch, spec)
    constant = calibration_median(spec)
    for panel in ("cross", "recent"):
        panel_score(torch, state, p, spec, panel, constant)
    known = incident(torch, state)
    store.publish_file(ROOT / "incident-recheck.json", data=store.encode(known))
    print("known case was retained", known["row"]["joint_flag"], flush=True)


if __name__ == "__main__":
    main()
