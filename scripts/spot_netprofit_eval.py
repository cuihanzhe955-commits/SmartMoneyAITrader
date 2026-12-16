"""One sealed, chronological evaluation per cohort. The later weights never touch the early years."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from scripts import spot_amplitude_eval as notes
from scripts import spot_amplitude_forward as past
from scripts import spot_amplitude_train as amplitude
from scripts import spot_netprofit_daily as daily
from scripts import spot_netprofit_data as data
from scripts import spot_netprofit_train as train
from scripts import spot_netprofit_verify as verify
from scripts import spot_shadow_data as ds
from scripts import spot_shadow_horizon_score as books

check = ds.check
WIDTH = len(data.ASSETS)


def controls(p, model_hashes, role):
    if role == "primary":
        check(set(model_hashes) == {"fit", "legacy-refit"}, "unauthorized later model")
        return (
            train.load_model(p, "fit", model_hashes["fit"]),
            train.load_model(p, "legacy-refit", model_hashes["legacy-refit"]),
            None,
        )
    check(role == "recent" and set(model_hashes) == {"recent_fit"}, "invalid comparison")
    check(ds.digest(amplitude.DEST / "model.json") == p["amplitude"], "amplitude hash")
    prior = amplitude.load()
    return train.load_model(p, "recent_fit", model_hashes["recent_fit"]), prior[0], prior


def predict(bundle, x, scale):
    net, leg, cal = bundle
    result = {"net": train.net_forecast(net, x, scale), "old": train.legacy_forecast(leg, x, scale)}
    if cal is not None:
        k = amplitude.forecast(cal, x, scale)
        check(np.array_equal(k["old"]["flag"], result["old"]["flag"]), "control drift")
        for key in ("new_raw", "new"):
            result["amplitude_" + key] = {**k[key], "net": train.after_cost(k[key]["pred"], train.SLIP)}
    return result


def batches(bars, start, bundle, assets):
    data.yield_for_desk()
    x = data.hd.panel(bars, assets, False)
    ids = np.arange(959, len(bars) - 241, 240, dtype=np.int64)
    check(len(ids) > 0 and np.array_equal(x["minute"], np.repeat(ids, WIDTH)), "decision grid changed")
    t0 = int(datetime.fromisoformat(start).replace(tzinfo=UTC).timestamp()) * 1000
    stamps = t0 + (ids + 1) * 60000
    paths = np.array([bars[k + 1 : k + 242] for k in ids], dtype=np.float64)
    gross = ((paths[:, -1] / paths[:, 0] - 1) * 1e4).ravel()
    drop = (paths[:, 1:].min(1) <= paths[:, 0] * 0.995).ravel()
    check(
        np.array_equal(gross, x["target"]) and np.array_equal(drop, x["drop"]), "forward label disagreement"
    )
    features = [past.online(bars[i - 915 : i + 1]) for i in ids]
    forward_x = np.concatenate([q[0] for q in features])
    forward_s = np.concatenate([q[1] for q in features])
    check(
        np.allclose(forward_x, x["x"], rtol=1e-6, atol=1e-6)
        and np.allclose(forward_s, x["scale"], rtol=1e-8, atol=1e-8),
        "causal parity",
    )
    preds = predict(bundle, x["x"], x["scale"])
    before = predict(bundle, forward_x, forward_s)
    for name, r in preds.items():
        check(
            np.array_equal(r["flag"], before[name]["flag"])
            and np.allclose(r["pred"], before[name]["pred"], atol=0.001, rtol=0),
            "different decision with causal inputs",
        )
    v = {"timestamp": np.repeat(stamps, WIDTH), "truth": gross, "drop": drop}
    for name, fields in preds.items():
        for k, a in fields.items():
            check(a.shape == gross.shape and np.isfinite(a).all(), "invalid estimate")
            v[name + "_" + k] = a
    return stamps, paths, v, tuple(preds)


def pool(inputs):
    families = inputs[0][-1]
    check(all(item[-1] == families for item in inputs), "mismatched families")
    return (
        np.concatenate([item[0] for item in inputs]),
        np.concatenate([item[1] for item in inputs]),
        {k: np.concatenate([item[2][k] for item in inputs]) for k in inputs[0][2]},
        families,
    )


def report(batch, journal=None):
    stamps, paths, v, families = batch
    check(np.array_equal(v["timestamp"], stamps.repeat(WIDTH)), "timestamp alignment")
    result = {}
    for name in families:
        mask = v[name + "_flag"]
        matrix = mask.reshape(-1, WIDTH)
        check(
            np.allclose(train.after_cost(v[name + "_pred"], train.SLIP), v[name + "_net"], atol=1e-9, rtol=0),
            "cost units changed",
        )
        check(np.all(np.isfinite(v[name + "_net"])) and np.all(v[name + "_net"][mask] > 0), "below cost")
        entries = [
            notes.make_entry(paths[j], int(stamps[j]), matrix[j], np.random.default_rng(int(stamps[j])))
            for j in np.flatnonzero(matrix.any(axis=1))
        ]
        summary = books.report(
            {
                "target": v["truth"],
                "actual_drop": v["drop"],
                "pred": v[name + "_pred"],
                "sd": v[name + "_sd"],
                "flag": mask,
                "loss": v[name + "_loss"],
            },
            entries,
        )
        summary["audit"] = verify.verify(stamps, paths, matrix, summary["books"]["signal"])
        for level, slip in (("base", train.SLIP), ("stress", 2 * train.SLIP)):
            analytic = float(train.after_cost(v["truth"][mask], slip).sum() * books.TICKET / 1e4)
            check(
                abs((summary["books"]["signal"][level]["net"] or 0.0) - analytic) < 1e-7,
                "training target differs from realized ledger",
            )
        summary["common_old"] = notes.overshoot(v["truth"], v[name + "_pred"], v["old_flag"])
        summary["on_selected"] = notes.overshoot(v["truth"], v[name + "_pred"], mask)
        summary["on_all"] = notes.overshoot(v["truth"], v[name + "_pred"], np.ones(len(mask), dtype=bool))
        summary["mean_net_bp"] = (
            float(train.after_cost(v["truth"][mask], train.SLIP).mean()) if mask.any() else None
        )
        if journal is not None:
            for entry in notes.audit_rows({name: entries}):
                journal.write(ds.encode(entry) + b"\n")
        result[name] = summary
    return result


def gate(monthly, total):
    reasons = list(books.gate({k: v["net"] for k, v in monthly.items()}, total["net"])["failures"])
    for level in ("base", "stress"):
        primary = total["net"]["books"]["signal"][level]
        ref = total["old"]["books"]["signal"][level]
        if primary["net"] is None or primary["net"] <= max(0, ref["net"] or 0):
            reasons.append(level + ":reference_or_cash")
    return {"passed": not reasons, "reasons": reasons, "promotion": False, "live": False}


def score(p, role, manifest, models):
    ref = "monthly.json" if role == "primary" else "daily.json"
    check(ds.digest(data.ROOT / ref) == manifest, "public inputs changed")
    bundle = controls(p, models, role)
    output = data.ROOT / role
    output.mkdir(exist_ok=False)
    ds.save(
        output / "before.json",
        {"at": ds.ms(), "protocol": data.LOCK, "models": models, "archive": manifest, "role": role},
    )
    inputs = []
    breakdown = {}
    minutes = 0
    if role == "primary":
        for month in p["primary"]:
            bars = data.months(p, manifest, month, "primary")
            batch = batches(bars, month + "-01", bundle, p["assets"])
            inputs.append(batch)
            minutes += bars.size
            breakdown[month] = report(batch)
            print("month audited", month, len(batch[0]), flush=True)
    else:
        entries = data.d.load_json(data.ROOT / ref)
        check([r["url"] for r in entries] == data.source_urls(p, True), "daily inventory")
        bars = daily.panel(data.ROOT / "daily", entries)
        minutes = bars.size
        inputs = [batches(bars, p["recent_days"][0], bundle, p["assets"])]
    joined = pool(inputs)
    with (output / "cashflows.jsonl").open("xb") as journal:
        total = report(joined, journal)
    with (output / "predictions.npz").open("xb") as handle:
        np.savez_compressed(handle, **joined[2])
    verdict = gate(breakdown, total) if role == "primary" else {"diagnostic_only": True, "promotion": False}
    result = {
        "protocol": data.LOCK,
        "cost_reconciled": True,
        "role": role,
        "models": models,
        "archive": manifest,
        "monthly": breakdown,
        "results": total,
        "gate": verdict,
        "signals": ds.digest(output / "predictions.npz"),
        "ledger": ds.digest(output / "cashflows.jsonl"),
        "labels": len(joined[2]["truth"]),
        "timestamps": len(joined[0]),
        "bars": int(minutes),
        "finished": ds.ms(),
        "account_access": False,
        "profit_verified": False,
    }
    digest = ds.save(output / "result.json", result)
    print("completed", role, digest, flush=True)
    return result
