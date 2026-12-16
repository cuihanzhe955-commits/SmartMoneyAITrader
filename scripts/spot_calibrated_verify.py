"""Read back both recovery stores, reproduce inference and independently settle all spot tickets."""

import json
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_eval as ev
from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_train as trainer
from scripts import spot_model_checkpoint as cp
from scripts import spot_model_store as store
from scripts import spot_patch_verify as prior

check = store.require


def verify_members(p, spec):
    vaults = trainer.bk.open_pair()
    summary = {}
    for row in spec["members"]:
        job = row["job"]
        phase = row["role"]
        check(job == f"cal15-{cfg.LOCK[:10]}-{phase}-{row['seed']}", "bad job label")
        steps = prior.expected_steps(p, spec["data"]["rows"], phase == "pre")
        folders = [store.safe_path(v.root / "checkpoints" / job) for v in vaults]
        identities = [store.safe_path(folder / "identity.json") for folder in folders]
        check(all(store.digest(f) == row["identity"] for f in identities), "checkpoint run changed")
        conf = cfg.old.fa.read(identities[0])["identity"]
        check(
            conf["inputs"]
            == {
                "data": spec["data"]["sha256"],
                "files": spec["files"],
                "source": spec["source"],
                "role": phase,
                "parent": row["parent"],
                "protocol": cfg.LOCK,
            },
            "checkpoint input mismatch",
        )
        check(
            conf["deterministic"] and not conf["tf32"] and conf["seed"] == row["seed"], "execution mismatch"
        )
        sources = [sorted(f.name for f in folder.glob("*.npz")) for folder in folders]
        check(sources[0] == sources[1] and len(steps) == len(sources[0]), "missing checkpoint replica")
        epoch_step = steps[-1] // p[phase + "_epochs"]
        selected = epoch_step * row["selected_epoch"]
        check(selected in steps and steps[-1] == row["steps"], "invalid epoch")
        weights = trainer.read_weights(trainer.OUT / row["file"], row["sha256"])
        for step, name in zip(steps, sources[0], strict=True):
            match = cp.FILENAME.fullmatch(name)
            check(match and int(match[1]) == step, "checkpoint index mismatch")
            files = [store.safe_path(d / name) for d in folders]
            raw = files[0].read_bytes()
            check(store.sha(raw) == match[2] == store.digest(files[1]), "replica digest mismatch")
            _, cursor, params = cp.decode(raw, row["identity"], step)
            epo, batch = divmod(step, epoch_step)
            check(
                cursor["next_batch"] == batch
                and cursor["epoch"] == epo
                and cursor["curve"] == row["curve"][:epo],
                "checkpoint history changed",
            )
            check(
                "rng.cpu" in params and "rng.cuda" in params and "opt.0.exp_avg" in params, "incomplete state"
            )
            if step == selected:
                model = {k.removeprefix("model."): v for k, v in params.items() if k.startswith("model.")}
                check(
                    model.keys() == weights.keys()
                    and all(np.array_equal(v, weights[k]) for k, v in model.items()),
                    "wrong model export",
                )
        summary[job] = {"steps": steps[-1], "retained": len(steps), "selected": selected}
    return summary


def settle(row, slip):
    """Apply the two cash movements directly, without the vectorized ledger implementation."""
    a, b = row["entry"], row["exit"]
    check(np.isfinite([a, b]).all() and min(a, b) > 0, "bad fill")
    units = 25 / (a * 1.0015 * 1.001)
    buy = units * a * (1 + slip)
    sale = units * b * (1 - slip)
    fees = (buy + sale) * 0.001
    return {
        "gross": units * (b - a),
        "slippage": units * (a + b) * slip,
        "fees": fees,
        "spent": buy * 1.001,
        "net": sale * 0.999 - buy * 1.001,
    }


def verify_tickets(result, v, journal, p):
    expected = {
        (name, int(v["timestamp"][i]), p["assets"][i % 8]): int(i)
        for name in p["arms"]
        for i in np.flatnonzero(v[name + "_flag"])
    }
    check(len(expected) == len(journal), "ticket count mismatch")
    totals = {k: {"base": 0.0, "stress": 0.0} for k in p["arms"]}
    for row in journal:
        name, t, s = row["arm"], row["time"], row["asset"]
        key = (name, t, s)
        check(key in expected and s in p["targets"], "duplicate or context ticket")
        i = expected.pop(key)
        check(
            row["entry_ms"] == t + 60_000 and row["exit_ms"] == t + 241 * 60_000, "incorrect execution delay"
        )
        check(
            abs(1e4 * (row["exit"] / row["entry"] - 1) - v["truth"][i]) < 1e-8
            and row["predicted_net_bp"] == v[name + "_net"][i] > 0,
            "unmatched signal",
        )
        for level, slip in (("base", 0.0015), ("stress", 0.003)):
            ledger = settle(row, slip)
            observed = row["cashflows"][level]
            check(
                ledger.keys() == observed.keys()
                and all(abs(x - observed[k]) < 1e-8 for k, x in ledger.items()),
                "independent cash flow mismatch",
            )
            totals[name][level] += ledger["net"]
    check(not expected, "missing ticket")
    for name, levels in totals.items():
        for level, net in levels.items():
            recorded = result["total"][name]["books"]["signal"][level]
            check(
                abs((recorded["net"] or 0) - net) < 1e-7 and abs(400 + net - recorded["cash"]) < 1e-7,
                "unreconciled cash",
            )
    return totals


def run():
    import torch

    torch.set_num_threads(1)
    p = cfg.plan()
    spec = trainer.validated()
    result = cfg.old.fa.read(ev.OUT / "result.json")
    check(
        result["input"] == ev.evaluation_id(p, spec) == cfg.old.fa.read(ev.OUT / "before.json"),
        "evaluation identity mismatch",
    )
    check(
        store.digest(ev.OUT / "tickets.jsonl") == result["tickets"]
        and store.digest(ev.OUT / "forecasts.npz") == result["forecasts"],
        "assessment file changed",
    )
    snapshots = verify_members(p, spec)
    inventory = ev.archives.verified()
    batches = []
    for month, batch, stats in ev.blocks(torch, p, inventory, spec):
        check(
            stats == result["coverage"][month]
            and ev.score.analyze(batch, p["assets"]) == result["monthly"][month],
            "monthly replay mismatch",
        )
        check(ev.diagnostic(batch) == result["diagnostics"][month], "diagnostic drift")
        batches.append(batch)
    whole = ev.score.ev.pool(batches)
    v = whole[2]
    with np.load(ev.OUT / "forecasts.npz", allow_pickle=False) as forecasts:
        check(
            set(forecasts.files) == set(v) and all(np.array_equal(x, forecasts[k]) for k, x in v.items()),
            "prediction replay mismatch",
        )
    pooled = ev.score.analyze(whole, p["assets"])
    diagnostics = ev.diagnostic(whole)
    check(
        pooled == result["total"] and diagnostics == result["diagnostics"]["pooled"], "pooled replay mismatch"
    )
    check(
        result["verdict"] == ev.assess(result["monthly"], pooled, result["coverage"], diagnostics),
        "verdict changed",
    )
    with (ev.OUT / "tickets.jsonl").open(encoding="utf8") as f:
        tickets = [json.loads(line) for line in f]
    totals = verify_tickets(result, v, tickets, p)
    output = {
        "windows": len(whole[0]),
        "exact_fields": len(v),
        "snapshots": snapshots,
        "matched_on_each_drive": sum(row["retained"] for row in snapshots.values()),
        "ticket_rows": len(tickets),
        "reconciled": totals,
        "result": store.digest(ev.OUT / "result.json"),
        "verifier": store.digest(Path(__file__)),
    }
    store.publish_file(cfg.ROOT / "reports/verification.json", data=store.encode(output))
    print(
        "reproduced",
        output["windows"],
        "windows",
        output["ticket_rows"],
        "tickets",
        output["matched_on_each_drive"],
        "per drive",
    )


if __name__ == "__main__":
    run()
