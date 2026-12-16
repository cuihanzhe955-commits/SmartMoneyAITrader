"""One frozen across-symbol replay. The evaluator has no exchange or promotion client."""

from pathlib import Path

import numpy as np

from scripts import spot_edge_archives as first
from scripts import spot_edge_data as data
from scripts import spot_edge_eval as score
from scripts import spot_edge_guard as guard
from scripts import spot_edge_train as control
from scripts import spot_flow_archives as fa
from scripts import spot_model_release as rel
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_archives as a
from scripts import spot_patch_features as features
from scripts import spot_patch_model as model
from scripts import spot_patch_train as train

OUT = a.ROOT / "holdout"
PAIR = ("scratch", "ssl")
check = store.require


def attach(v, role, raw, bias):
    """Both new arms can only reject existing signals. Never expand their universe."""
    old = v["old_flag"]
    check(
        role in PAIR
        and old.dtype == bool
        and (old <= v["eligible"]).all()
        and abs(bias) <= 30
        and all(
            raw[k].shape == old.shape and np.isfinite(raw[k]).all()
            for k in ("pred", "up", "loss", "win", "sd")
        )
        and (raw["sd"] >= 0).all()
        and all(((raw[k] >= 0) & (raw[k] <= 1)).all() for k in ("loss", "win", "up")),
        "invalid patch prediction",
    )
    point = raw["pred"] + bias
    v[role + "_raw"] = raw["pred"]
    v[role + "_corrected"] = point
    for k in ("up", "loss", "sd", "win"):
        v[role + "_raw_" + k] = raw[k]
    for k in ("up", "loss", "sd"):
        v[role + "_" + k] = (v["old_" + k] + raw[k]) / 2
    v[role + "_pred"] = (point + v["old_pred"]) / 2
    net = tr.after_cost(v[role + "_pred"], tr.SLIP)
    v[role + "_net"] = net
    v[role + "_flag"] = old & v["eligible"] & (net > 12.5 * v[role + "_loss"])


def load_pair(torch, spec):
    nets = {role: [] for role in PAIR}
    for e in spec["members"]:
        if e["arm"] in nets:
            with np.load(train.OUT / e["file"], allow_pickle=False) as f:
                nets[e["arm"]].append(model.load(torch, dict(f)))
    return nets


def blocks(torch, p, inventory, spec):
    base = first.plan()
    candidate = control.load_model(base)
    parents = control.members(base)
    bundle, coef = data.d.frozen(fa.plan())
    models = load_pair(torch, spec)
    prev = np.column_stack([a.read(p, s, p["context_warmup"][0])[0][-8 * 1440 :] for s in fa.RATES])
    for month in p["holdout"]:
        a.ds.yield_for_desk()
        rows = [a.read(p, s, month, None if s in fa.RATES else inventory) for s in p["assets"]]
        bars, tape = [np.stack(v, axis=1) for v in zip(*rows, strict=True)]
        rates = tuple(a.read(p, s, month, inventory, rate=True) for s in fa.RATES)
        pair = bars[:, [2, 4]]
        hours, h0 = data.context(np.vstack([prev, pair]), month)
        prev = pair[-8 * 1440 :].copy()
        t, stamps, v, x, scale, stats = data.features(bars, tape, rates, hours, h0, month, bundle, coef)
        data.decide(v, x, scale, parents, candidate, base["arms"])
        guard.veto(v)
        patch = features.patches(bars, tape, t)
        # Repeat the first, middle and final decisions using a physically truncated history.
        for j in np.unique([0, len(t) // 2, len(t) - 1]):
            end = t[j] + 1
            cut = features.patches(bars[:end], tape[:end], t[j : j + 1])
            check(np.array_equal(cut, patch[j * 8 : (j + 1) * 8]), "future features")
        X = features.normalize(patch, spec["data"]["norm"])
        for role, nets in models.items():
            raw = model.decode([model.predict(torch, net, X) for net in nets])
            attach(v, role, raw, spec["correction"][role]["bias_bp"])
        paths = data.realize(bars, t, stamps, v)
        y, dip = features.label(bars, t)
        check(np.array_equal(y, v["truth"]) and np.array_equal(dip, v["drop"]), "target disagreement")
        stats.update(funding_rows=[len(r) for r in rates], eligible_rows=int(v["eligible"].sum()))
        yield month, (stamps, paths, v, tuple(p["arms"])), stats


def diagnostic(batch):
    v = batch[2]
    out = {}
    for scope, keep in (("all", v["eligible"]), ("common", v["old_flag"])):
        target = v["truth"][keep]
        q = {"rows": len(target)}
        if len(target):
            q.update(gross_bp=float(target.mean()), flat_mae=float(np.abs(target).mean()))
            for role in PAIR:
                pred = v[role + "_raw"][keep]
                risk = v[role + "_raw_loss"][keep]
                up = v[role + "_raw_up"][keep]
                q[role] = {
                    "raw_mean": float(pred.mean()),
                    "raw_mae": float(np.abs(target - pred).mean()),
                    "bias": float((pred - target).mean()),
                    "calibrated_mae": float(np.abs(target - v[role + "_corrected"][keep]).mean()),
                    "risk_brier": float(np.mean((risk - v["drop"][keep]) ** 2)),
                    "direction_brier": float(np.mean((up - (target > 0)) ** 2)),
                    "direction_accuracy": float(np.mean((up > 0.5) == (target > 0))),
                }
        out[scope] = q
    return out


def assess(monthly, total, coverage, diag):
    # Reuse the frozen threshold logic, assigning its candidate slot to the SSL arm.
    def remap(r):
        return {("edge" if k == "ssl" else "prior_edge" if k == "edge" else k): v for k, v in r.items()}

    out = score.assess({m: remap(r) for m, r in monthly.items()}, remap(total), coverage)
    q = diag["all"]
    if q["ssl"]["raw_mae"] >= q["scratch"]["raw_mae"]:
        out["failures"].append("no_improvement_in_raw_mae")
    out["passed"] = not out["failures"]
    return out


def run():
    import torch

    torch.set_num_threads(1)
    p = a.plan()
    spec = train.validated()
    src = rel.locate("patch24-source", p["parent"])
    check(src == spec["source"], "wrong source release")
    release = rel.locate("patch24-weights", src)
    inventory = a.verified()
    check(
        score.books.TICKET == p["costs"]["ticket"]
        and tr.SLIP * 1e4 == p["costs"]["slip_bps_each"]
        and tr.FEE * 1e4 == p["costs"]["fee_bps_each"],
        "cost mismatch",
    )
    plan = {
        "protocol": a.LOCK,
        "weights": release,
        "sealed": store.digest(a.ROOT / "sealed.json"),
        "archives": store.digest(a.ROOT / "archives.json"),
        "evaluator": store.digest(Path(__file__)),
        "engine": store.digest(score.__file__),
        "controls": store.digest(data.__file__),
    }
    with store.exclusive(a.ROOT / "evaluator.lock"):
        store.publish_file(OUT / "before.json", data=store.encode(plan))
        inputs, coverage, monthly, quality = [], {}, {}, {}
        for m, batch, stats in blocks(torch, p, inventory, spec):
            inputs.append(batch)
            coverage[m] = stats
            monthly[m] = score.analyze(batch, p["assets"])
            quality[m] = diagnostic(batch)
            print("audited", m, stats["available"], stats["grid"], flush=True)
        check(list(monthly) == p["holdout"], "missing dates")
        combined = score.ev.pool(inputs)
        total = score.analyze(combined, p["assets"])
        score.fe.reconcile(monthly, total, p["arms"])
        quality["pooled"] = diagnostic(combined)
        verdict = assess(monthly, total, coverage, quality["pooled"])
        journal = b"".join(
            store.encode(r) + b"\n" for role in p["arms"] for r in score.tickets(combined, p["assets"], role)
        )
        store.publish_file(OUT / "tickets.jsonl", data=journal)
        pred = control.publish_npz(OUT / "forecasts.npz", combined[2])
        result = {
            "input": plan,
            "coverage": coverage,
            "monthly": monthly,
            "total": total,
            "diagnostics": quality,
            "verdict": verdict,
            "tickets": store.sha(journal),
            "forecasts": pred,
            "cash": 0,
            "execution": "offline",
        }
        store.publish_file(OUT / "result.json", data=store.encode(result))
        print("holdout", store.digest(OUT / "result.json"), "gate", verdict["passed"], flush=True)


if __name__ == "__main__":
    run()
