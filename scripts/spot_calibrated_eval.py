"""Single-use evaluation: one fixed panel, seven controls, two ablations, one candidate."""

from pathlib import Path

import numpy as np

from scripts import spot_calibrated_archives as archives
from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as model
from scripts import spot_calibrated_train as train
from scripts import spot_edge_data as data
from scripts import spot_edge_eval as score
from scripts import spot_model_release as rel
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr
from scripts import spot_patch_eval as old
from scripts import spot_patch_features as features
from scripts import spot_patch_model as patch

OUT = cfg.ROOT / "holdout"
check = store.require


def blocks(torch, p, inventory, spec):
    base = old.first.plan()
    parents = old.control.members(base)
    original = old.control.load_model(base)
    bundle, coef = data.d.frozen(old.fa.plan())
    teacher = old.train.validated()
    previous = old.load_pair(torch, teacher)
    current = [
        model.load(torch, train.read_weights(train.OUT / e["file"], e["sha256"]))
        for e in spec["members"]
        if e["role"] == "fine"
    ]
    check(
        len(current) == 3 and teacher["data"]["norm"] == spec["data"]["norm"],
        "member or normalization mismatch",
    )
    warm = p["context_warmup"][0]
    prev = np.column_stack([archives.read(p, s, warm, inventory)[0][-8 * 1440 :] for s in old.fa.RATES])
    for m in p["holdout"]:
        cfg.old.ds.yield_for_desk()
        rows = [archives.read(p, s, m, inventory) for s in p["assets"]]
        bars, tape = (np.stack(r, axis=1) for r in zip(*rows, strict=True))
        rates = tuple(archives.read(p, s, m, inventory, rate=True) for s in old.fa.RATES)
        pair = bars[:, [2, 4]]
        hours, h0 = data.context(np.vstack([prev, pair]), m)
        prev = pair[-8 * 1440 :].copy()
        t, stamps, v, x, scale, stats = data.features(bars, tape, rates, hours, h0, m, bundle, coef)
        data.decide(v, x, scale, parents, original, base["arms"])
        old.guard.veto(v)
        history = features.patches(bars, tape, t)
        for j in {0, len(t) // 2, len(t) - 1}:
            end = t[j] + 1
            cut = features.patches(bars[:end], tape[:end], t[j : j + 1])
            check(np.array_equal(history[j * 8 : j * 8 + 8], cut), "future information in model inputs")
        inputs = features.normalize(history, spec["data"]["norm"])
        for role, nets in previous.items():
            raw = patch.decode([patch.predict(torch, net, inputs) for net in nets])
            old.attach(v, role, raw, teacher["correction"][role]["bias_bp"])
        new = model.decode([patch.predict(torch, net, inputs) for net in current])
        check("truth" not in v and "drop" not in v, "premature labels")
        model.attach(v, new, spec["correction"])
        paths = data.realize(bars, t, stamps, v)
        y, dip = features.label(bars, t)
        check(np.array_equal(y, v["truth"]) and np.array_equal(dip, v["drop"]), "time alignment")
        stats.update(funding_rows=[len(r) for r in rates], eligible_rows=int(v["eligible"].sum()))
        yield m, (stamps, paths, v, tuple(p["arms"])), stats


def diagnostic(batch):
    _, _, v, arms = batch
    mask = v["eligible"]
    truth = v["truth"]
    ref = old.diagnostic(batch)
    ranking = {}
    for role in arms:
        take = v[role + "_flag"]
        pred = v[role + "_pred"]
        net = v[role + "_net"]
        margin = net - 12.5 * v[role + "_loss"]
        # Rank and measure all opportunities for diagnosis only. No counterfactual tickets.
        slots = np.where(mask, margin, -np.inf).reshape(-1, 8).argmax(1)
        idx = np.arange(len(slots)) * 8 + slots
        check(mask[idx].all() and not take[~mask].any(), "context leakage")
        winner = truth[idx]
        basket = truth[mask].reshape(-1, 6).mean(1)
        ranking[role] = {
            "maximum_forecast_bp": float(pred[mask].max()),
            "estimated_positive_after_cost": int(((net > 0) & mask).sum()),
            "estimated_positive_after_buffer": int(((margin > 0) & mask).sum()),
            "tickets": int(take.sum()),
            "new_vs_old": int((take & ~v["old_flag"]).sum()),
            "top_gross_bp": float(winner.mean()),
            "top_minus_basket_bp": float((winner - basket).mean()),
            "basket_gross_bp": float(basket.mean()),
            "top_cost_win_rate": float((tr.after_cost(winner, tr.SLIP) > 0).mean()),
            "top_predicted_bp": float(pred[idx].mean()),
            "direction_hit": float(((v[role + "_up"][mask] > 0.5) == (truth[mask] > 0)).mean()),
        }
        if role in {"raw15", "cal15", "veto15"}:
            check(
                take.reshape(-1, 8).sum(1).max() <= 1 and (margin[take] > 0).all(),
                "bad single-ticket decision",
            )
    return {
        "comparison": ref,
        "ranking": ranking,
        "opportunities": int(mask.sum()),
        "raw_mae": float(np.abs(v["raw15_pred"][mask] - truth[mask]).mean()),
        "adjusted_mae": float(np.abs(v["cal15_pred"][mask] - truth[mask]).mean()),
    }


def assess(monthly, total, coverage, diagnostics):
    def slot(record):
        return {
            ("edge" if k == "cal15" else "prior_edge" if k == "edge" else k): v for k, v in record.items()
        }

    out = score.assess({m: slot(r) for m, r in monthly.items()}, slot(total), coverage)
    if diagnostics["raw_mae"] >= diagnostics["comparison"]["all"]["scratch"]["raw_mae"]:
        out["failures"].append("unadjusted_mae_vs_scratch")
    if diagnostics["adjusted_mae"] >= total["scratch"]["quality"]["mae"]:
        out["failures"].append("adjusted_mae_vs_previous_scratch")
    out["passed"] = not out["failures"]
    return out


def evaluation_id(p, spec):
    check(rel.locate("cal15-source", p["parent"]) == spec["source"], "invalid source provenance")
    release = rel.locate("cal15-weights", spec["source"])
    check(
        score.books.TICKET == p["costs"]["ticket"]
        and score.books.CAPITAL == p["costs"]["capital"]
        and score.books.FEE == tr.FEE
        and score.books.SLIP == tr.SLIP,
        "wrong replay budget",
    )
    return {
        "protocol": cfg.LOCK,
        "weights": release,
        "model": store.digest(train.OUT / "model.json"),
        "archives": store.digest(cfg.ROOT / "archives.json"),
        "sources": {
            Path(f.__file__).name: store.digest(f.__file__)
            for f in (archives, model, score, old, data, score.books, score.audit, score.cm)
        },
        "evaluator": store.digest(__file__),
    }


def run():
    import torch

    torch.set_num_threads(1)
    p = cfg.plan()
    spec = train.validated()
    inventory = archives.verified()
    evidence = evaluation_id(p, spec)
    with store.exclusive(cfg.ROOT / "eval.lock"):
        check(not (OUT / "result.json").exists(), "evaluation already sealed")
        store.publish_file(OUT / "before.json", data=store.encode(evidence))
        batches, monthly, coverage, details = [], {}, {}, {}
        for month, batch, stats in blocks(torch, p, inventory, spec):
            monthly[month] = score.analyze(batch, p["assets"])
            coverage[month] = stats
            details[month] = diagnostic(batch)
            batches.append(batch)
            print("audited", month, stats["available"], stats["grid"], flush=True)
        check(list(monthly) == p["holdout"], "incomplete evaluation")
        whole = score.ev.pool(batches)
        total = score.analyze(whole, p["assets"])
        score.fe.reconcile(monthly, total, p["arms"])
        details["pooled"] = diagnostic(whole)
        verdict = assess(monthly, total, coverage, details["pooled"])
        journal = b"".join(
            store.encode(row) + b"\n" for name in p["arms"] for row in score.tickets(whole, p["assets"], name)
        )
        check(evidence == evaluation_id(cfg.plan(), train.validated()), "evaluation provenance changed")
        store.publish_file(OUT / "tickets.jsonl", data=journal)
        forecast = old.control.publish_npz(OUT / "forecasts.npz", whole[2])
        result = {
            "input": evidence,
            "monthly": monthly,
            "total": total,
            "coverage": coverage,
            "diagnostics": details,
            "verdict": verdict,
            "tickets": store.sha(journal),
            "forecasts": forecast,
            "execution": "historical shadow only",
            "cash_net": 0,
            "candidate": "cal15",
        }
        store.publish_file(OUT / "result.json", data=store.encode(result))
        print("sealed", store.digest(OUT / "result.json"), "gate", verdict["passed"], flush=True)


if __name__ == "__main__":
    run()
