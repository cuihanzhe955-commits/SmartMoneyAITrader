"""A separate, fixed next-quarter replication. Never tunes the candidate or opens a trading connection."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts import spot_calibrated_archives as archive
from scripts import spot_calibrated_eval as primary
from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as model
from scripts import spot_calibrated_pair as pair
from scripts import spot_calibrated_train as train
from scripts import spot_calibrated_verify as audit
from scripts import spot_edge_data as data
from scripts import spot_edge_eval as score
from scripts import spot_model_store as store
from scripts import spot_patch_eval as old
from scripts import spot_patch_features as features
from scripts import spot_patch_model as patch
from scripts import spot_train_scratch as scratch

LOCK = "7a39f0ceaeee30abeedb23ce6942964e2473ee524b5c45096fa78d773bc4094a"
OUT = cfg.ROOT / "confirmation"
check = store.require


def plan():
    path = store.safe_path(cfg.ROOT / "before/confirmation.json")
    check(store.digest(path) == LOCK, "confirmation protocol drift")
    trial = cfg.old.fa.read(path)
    parent = cfg.plan()
    check(
        trial["primary"] == cfg.LOCK
        and trial["paired_lock"] == pair.LOCK
        and trial["sealed_weights"] == archive._model_digest()
        and trial["first_score"] == store.digest(primary.OUT / "result.json"),
        "unbound prior experiment",
    )
    check(
        all(trial[k] == parent[k] for k in ("assets", "targets", "costs", "permissions"))
        and trial["arms"] == parent["arms"] + ["random_raw15", "random15"]
        and trial["context_warmup"] == [parent["holdout"][-1]]
        and trial["holdout"] == ["2026-01", "2026-02", "2026-03"],
        "changed replication definitions",
    )
    return trial


def path_for(url, remote):
    name = url.rsplit("/", 1)[1]
    if url in remote:
        return store.safe_path(OUT / "public" / name)
    sub = "gpu2/public" if name.endswith("-2025-12.zip") else "gpu2/four_hour/public"
    return store.safe_path(archive.CONTEXT / sub / name)


def inventory(p):
    remote, local = archive.sources(p)
    doc = cfg.old.fa.read(store.safe_path(OUT / "archives.json"))
    check(
        doc["protocol"] == LOCK
        and doc["code"] == store.digest(__file__)
        and [r["url"] for r in doc["files"]] == remote + local,
        "archive receipt mismatch",
    )
    result = {}
    for row in doc["files"]:
        u = row["url"]
        f = path_for(u, remote)
        archive._verify(f, row, u)
        result[u] = (f, row)
    return result


def fetch():
    p = plan()
    remote, local = archive.sources(p)
    if (OUT / "archives.json").exists():
        inventory(p)
        return
    local_rows = [archive._entry(path_for(u, remote), u) for u in local]
    api = cfg.old.ds.Public({"fit": [], "primary": [], "recent_days": []})
    api.allow = set(remote) | {url + ".CHECKSUM" for url in remote}
    rows = []
    try:
        for u in remote:
            cfg.old.ds.yield_for_desk()
            f = path_for(u, remote)
            rows.append(archive._entry(f, u, api))
            print(len(rows), f.name, rows[-1]["bytes"], flush=True)
    finally:
        api.close()
    store.publish_file(
        OUT / "archives.json",
        data=store.encode({"protocol": LOCK, "code": store.digest(__file__), "files": rows + local_rows}),
    )
    inventory(p)


def read(files, symbol, m, rate=False):
    u = old.fa.funding(symbol, m) if rate else cfg.old.ds.archive.archive_url(symbol, m)
    check(u in files, "unregistered input")
    f, info = files[u]
    archive._verify(f, info, u)
    values = archive._load(f, rate)
    if rate:
        return archive._funding(values, m)
    bars, tape = archive._spot(values, m)
    check(
        np.isfinite(bars).all() and np.isfinite(tape).all(),
        "missing minute; no conditioning on future completeness",
    )
    return bars, tape


def matched_arms(v, raw, coeff):
    comp = {k: v[k] for k in ("eligible", "old_flag")}
    model.attach(comp, raw, coeff)
    for name, new in (("raw15", "random_raw15"), ("cal15", "random15")):
        for k in ("flag", "pred", "net", "sd", "win", "up", "loss"):
            v[new + "_" + k] = comp[name + "_" + k]


def blocks(torch, p, files, candidate, random):
    base = old.first.plan()
    edge = old.control.load_model(base)
    parents = old.control.members(base)
    bundle, coef = data.d.frozen(old.fa.plan())
    teacher = old.train.validated()
    previous = old.load_pair(torch, teacher)
    current = [
        model.load(torch, train.read_weights(train.OUT / e["file"], e["sha256"]))
        for e in candidate["members"]
        if e["role"] == "fine"
    ]
    baseline = [
        model.load(torch, train.read_weights(pair.DIR / e["file"], e["sha256"])) for e in random["members"]
    ]
    check(
        len(current) == len(baseline) == 3 and teacher["data"]["norm"] == candidate["data"]["norm"],
        "unpaired ensemble",
    )
    prev = np.column_stack([read(files, s, p["context_warmup"][0])[0][-8 * 1440 :] for s in old.fa.RATES])
    for month in p["holdout"]:
        cfg.old.ds.yield_for_desk()
        rows = [read(files, s, month) for s in p["assets"]]
        bars, tape = (np.stack(a, axis=1) for a in zip(*rows, strict=True))
        rates = tuple(read(files, s, month, True) for s in old.fa.RATES)
        anchors = bars[:, [2, 4]]
        hours, h0 = data.context(np.vstack([prev, anchors]), month)
        prev = anchors[-8 * 1440 :].copy()
        t, stamps, v, features0, scale, stats = data.features(
            bars, tape, rates, hours, h0, month, bundle, coef
        )
        check(
            np.array_equal(t, np.arange(1679, len(bars) - 241, 240)) and stats["coverage"] == 1,
            "incomplete cohort",
        )
        data.decide(v, features0, scale, parents, edge, base["arms"])
        old.guard.veto(v)
        x = features.patches(bars, tape, t)
        for k in (0, len(t) // 2, len(t) - 1):
            cut = features.patches(bars[: t[k] + 1], tape[: t[k] + 1], t[k : k + 1])
            check(np.array_equal(cut, x[8 * k : 8 * k + 8]), "future inputs changed prediction")
        x = features.normalize(x, candidate["data"]["norm"])
        for name, nets in previous.items():
            forecast = patch.decode([patch.predict(torch, net, x) for net in nets])
            old.attach(v, name, forecast, teacher["correction"][name]["bias_bp"])
        check(not {"truth", "drop"}.intersection(v), "premature label")
        model.attach(
            v, model.decode([patch.predict(torch, net, x) for net in current]), candidate["correction"]
        )
        matched_arms(
            v, model.decode([patch.predict(torch, net, x) for net in baseline]), random["correction"]
        )
        paths = data.realize(bars, t, stamps, v)
        gross, dip = features.label(bars, t)
        check(
            np.array_equal(v["truth"], gross) and np.array_equal(v["drop"], dip),
            "incorrect execution chronology",
        )
        stats.update(funding_rows=[len(r) for r in rates], eligible_rows=int(v["eligible"].sum()))
        yield month, (stamps, paths, v, tuple(p["arms"])), stats


def attribution(journal, name):
    rows = [r for r in journal if r["arm"] == name]
    out = {}
    for level in ("base", "stress"):
        by_symbol = {}
        gains = []
        for row in rows:
            value = row["cashflows"][level]["net"]
            sym = row["asset"]
            by_symbol[sym] = by_symbol.get(sym, 0) + value
            gains.append(value)
        out[level] = {
            "net_by_asset": by_symbol,
            "best_ticket": max(gains, default=None),
            "without_best_ticket": sum(gains) - max(gains) if len(gains) > 1 else None,
            "without_best_asset": sum(gains) - max(by_symbol.values()) if len(by_symbol) > 1 else None,
        }
    return out


def evaluate():
    import torch

    torch.set_num_threads(1)
    p = plan()
    _, candidate, random = pair.validated()
    files = inventory(p)
    evidence = {
        "protocol": LOCK,
        "model": p["sealed_weights"],
        "paired_model": store.digest(pair.DIR / "model.json"),
        "archives": store.digest(OUT / "archives.json"),
        "code": store.digest(__file__),
        "primary": primary.evaluation_id(cfg.plan(), candidate),
    }
    store.publish_file(OUT / "before.json", data=store.encode(evidence))
    batches, coverage, monthly = [], {}, {}
    for month, batch, stats in blocks(torch, p, files, candidate, random):
        batches.append(batch)
        coverage[month] = stats
        monthly[month] = score.analyze(batch, p["assets"])
        print("confirm", month, stats["available"], stats["grid"], flush=True)
    check(list(monthly) == p["holdout"], "missing months")
    whole = score.ev.pool(batches)
    total = score.analyze(whole, p["assets"])
    score.fe.reconcile(monthly, total, p["arms"])
    diagnostic = primary.diagnostic(whole)
    verdict = primary.assess(monthly, total, coverage, diagnostic)
    ticket_rows = [r for arm in p["arms"] for r in score.tickets(whole, p["assets"], arm)]
    audit.verify_tickets({"total": total}, whole[2], ticket_rows, p)
    sensitivity = {name: attribution(ticket_rows, name) for name in p["arms"]}
    for level in ("base", "stress"):
        if (sensitivity["cal15"][level]["without_best_ticket"] or 0) <= 0:
            verdict["failures"].append(level + ":remove_best_ticket")
    verdict["passed"] = not verdict["failures"]
    ledger = b"".join(store.encode(row) + b"\n" for row in ticket_rows)
    store.publish_file(OUT / "tickets.jsonl", data=ledger)
    forecast = old.control.publish_npz(OUT / "forecasts.npz", whole[2])
    result = {
        "input": evidence,
        "monthly": monthly,
        "total": total,
        "coverage": coverage,
        "diagnostics": diagnostic,
        "verdict": verdict,
        "sensitivity": sensitivity,
        "tickets": store.sha(ledger),
        "forecasts": forecast,
        "comparison_only": True,
        "execution": "none",
        "promotion": False,
        "reconciled": True,
    }
    # Immutable publication also verifies exact reproduction on a second run.
    store.publish_file(OUT / "result.json", data=store.encode(result))
    print("reconciled", len(ticket_rows), "tickets", store.digest(OUT / "result.json"), flush=True)


def command(exe, action):
    check(action in ("fetch", "evaluate"), "invalid action")
    script = (
        "import sys\nfrom scripts.spot_train_scratch import _offline,_worker\n_worker(False)\n"
        + ("" if action == "fetch" else "sys.addaudithook(_offline)\n")
        + "from scripts import spot_calibrated_confirmation as c\n"
        "with c.store.exclusive(c.cfg.ROOT/'confirm.lock'):\n"
        f"    c.{action}()"
    )
    return [str(exe), "-B", "-s", "-X", "utf8", "-u", "-c", script]


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fetch", "evaluate"))
    action = parser.parse_args().action
    root = Path(__file__).resolve().parents[1]
    exe = root / "artifacts/dec12-weekly-gpu/env/Scripts/python.exe"
    check(sys.platform == "win32" and exe.is_file(), "Windows research environment required")
    with scratch.scratch() as tmp:
        proc = subprocess.run(
            command(exe, action),
            cwd=root,
            env=scratch.environment(tmp),
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW,
            check=False,
        )
    check(not tmp.exists(), "scratch cleanup")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(run())
