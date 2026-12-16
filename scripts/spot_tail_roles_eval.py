"""Replay and independently price the registered two-month role split. No order APIs."""

from pathlib import Path

import numpy as np

from scripts import spot_analogy as memory
from scripts import spot_analogy_eval as retrieval
from scripts import spot_edge_eval as score
from scripts import spot_model_store as store
from scripts import spot_tail_comparison as independent
from scripts import spot_tail_eval as parent
from scripts import spot_tail_roles as roles

OUT, check = roles.ROOT, store.require


def add_decisions(v, when, q, radius):
    eligible = v["eligible"]
    check(
        np.array_equal(v["timestamp"][eligible], when),
        "memory observation misalignment",
    )
    flags, diagnostics = roles.decisions(
        v["old_flag"],
        v["old_pred"],
        v["old_net"],
        v["tail_loss"],
        v["tail_extreme"],
        v["tail_excess"],
        eligible,
        q["frequency"],
        q["radius"],
        radius,
    )
    v.update(diagnostics)
    for arm, mask in flags.items():
        v[arm + "_flag"] = mask
        for key in ("pred", "net", "sd", "up", "loss"):
            ref = "tail" if key == "loss" and arm != "old_one" else "old"
            v[arm + "_" + key] = v[ref + "_" + key]


def rebuild(p, files, values, totals):
    t, paths = independent.paths(p, values, files)
    flags = {a: values[a + "_flag"].reshape(-1, 8) for a in p["arms"]}
    ledger = {a: {} for a in flags}
    changes = {}
    for level, slip in score.LEVELS.items():
        gains = {}
        for arm, selected in flags.items():
            ledger[arm][level], gains[arm] = independent.ledger(
                t, paths, selected, slip
            )
        changes[level] = {
            a + "_to_" + b: independent.paired(flags[a], flags[b], gains[a], gains[b])
            for a, b in (
                ("old", "old_one"),
                ("old", "roles"),
                ("old_one", "roles"),
                ("roles", "roles_memory"),
            )
        }
    independent.cross_check(ledger, totals)
    return ledger, changes


def accept(monthly, total, coverage, risk, attribution):
    def mapped(record):
        return {
            ("edge" if k == "roles" else k): v
            for k, v in record.items()
            if k != "roles_memory"
        }

    verdict = score.assess(
        {k: mapped(v) for k, v in monthly.items()}, mapped(total), coverage
    )
    bad = verdict["failures"]
    for level in score.LEVELS:
        if (attribution["roles"][level]["without_best_ticket"] or 0) <= 0:
            bad.append(level + ":remove_best_ticket")
    for metric in ("tail_brier", "downside_mae", "adverse_mae"):
        if risk[metric] >= risk["baseline_" + metric]:
            bad.append("risk:" + metric)
    verdict["passed"] = not bad
    return verdict


def evaluate():
    import torch

    torch.set_num_threads(1)
    p = roles.plan()
    files = roles.inventory(p)
    _, spec = parent.fit.validated()
    _, control, random = parent.confirm.pair.validated()
    check(
        score.books.CAPITAL == 400
        and score.books.TICKET == 25
        and score.books.FEE == parent.tr.FEE == 0.001
        and score.LEVELS == {"base": 0.0015, "stress": 0.003},
        "pricing drift",
    )
    library, fitted = memory.ready()
    x, when = retrieval.queries(p, files, spec)
    q = memory.query(library, x, when)
    nets = parent.load_models(torch, spec)
    batches, monthly, coverage, offset = [], {}, {}, 0
    for month, batch, stats in parent.attach(
        torch, p, files, spec, nets, control, random
    ):
        current = batch[2]
        end = offset + int(current["eligible"].sum())
        add_decisions(
            current,
            when[offset:end],
            {k: v[offset:end] for k, v in q.items()},
            fitted["radius"],
        )
        batches.append(batch)
        monthly[month] = score.analyze(batch, p["assets"])
        coverage[month] = stats
        offset = end
    check(list(monthly) == p["holdout"] and offset == len(when), "partial evaluation")
    whole = score.ev.pool(batches)
    values = whole[2]
    total = score.analyze(whole, p["assets"])
    score.fe.reconcile(monthly, total, p["arms"])
    tickets = [r for a in p["arms"] for r in score.tickets(whole, p["assets"], a)]
    audit = parent.audit.verify_tickets({"total": total}, values, tickets, p)
    attribution = {a: parent.confirm.attribution(tickets, a) for a in p["arms"]}
    risk = parent.risk(values, spec)
    ledger, changes = rebuild(p, files, values, total)
    verdict = accept(monthly, total, coverage, risk, attribution)
    check(roles.seal() == roles.data.read(OUT / "before.json"), "late source drift")
    journal = b"".join(store.encode(row) + b"\n" for row in tickets)
    evidence = {
        "protocol": roles.LOCK,
        "source": store.digest(Path(__file__)),
        "archives": store.digest(OUT / "archives.json"),
        "decision": roles.seal(),
        "tickets": store.sha(journal),
    }
    result = {
        "evidence": evidence,
        "months": monthly,
        "coverage": coverage,
        "total": total,
        "reconciled": True,
        "audit": audit,
        "books": ledger,
        "changes": changes,
        "attribution": attribution,
        "risk": risk,
        "verdict": verdict,
        "execution": "none",
        "memory_unfamiliar": int(values["role_unfamiliar"].sum()),
        "positions": offset,
        "decision_times": len(whole[0]),
    }
    store.encode(result)
    store.publish_file(OUT / "tickets.jsonl", data=journal)
    evidence["forecasts"] = parent.fit.export.publish_npz(OUT / "forecasts.npz", values)
    evidence["neighbors"] = parent.fit.export.publish_npz(
        OUT / "neighbors.npz", {"time": when, **q}
    )
    store.publish_file(OUT / "result.json", data=store.encode(result))
    print("reconciled", len(tickets), "verdict", verdict, flush=True)
    for name, book in ledger.items():
        print(
            name,
            *(book["base"][k] for k in ("tickets", "net", "drawdown_pct")),
            book["stress"]["net"],
        )


if __name__ == "__main__":
    evaluate()
