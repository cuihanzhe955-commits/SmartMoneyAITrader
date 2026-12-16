"""Read only the old holdout. Replay the *entire* frozen rejected set, not a replacement strategy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts import spot_netprofit_data as d
from scripts import spot_netprofit_eval as ev
from scripts import spot_netprofit_train as tr
from scripts import spot_shadow_data as ds

ROOT = Path("artifacts/dec14-filter-v1")
PRIOR = "cb6fcb4c18cebceb6d02a565072b80d6c57e05f68b452171ca2f4a53536c26ad"
check = ds.check


def rejected(v):
    eligible = (v["net_net"] > v["net_net_sd"]) & (v["net_up"] > 0.5)
    check(np.array_equal(eligible & (v["net_buy"] > 0.5), v["net_flag"]), "policy flag drift")
    return eligible & (v["net_buy"] <= 0.5)


def subset(batch):
    stamps, paths, v, _ = batch
    mask = rejected(v)
    fields = {**v, "net_flag": mask}
    for suffix, sel in (("overlap", mask & v["old_flag"]), ("unique", mask & ~v["old_flag"])):
        fields.update({suffix + "_" + key: v["net_" + key] for key in ("pred", "sd", "up", "loss", "net")})
        fields[suffix + "_flag"] = sel
    return stamps, paths, fields, ("net", "overlap", "unique", "old")


def attribution(v):
    mask = rejected(v)
    ret = tr.after_cost(v["truth"], tr.SLIP) * 25 / 1e4
    by_asset = {
        a: float(r[s].sum())
        for a, r, s in zip(d.ASSETS, ret.reshape(-1, 8).T, mask.reshape(-1, 8).T, strict=True)
    }
    picked = ret[mask]
    per_slot = (ret * mask).reshape(-1, 8).sum(1)
    return {
        "symbols": by_asset,
        "wins": int((picked > 0).sum()),
        "losses": int((picked < 0).sum()),
        "without_biggest_winner": float(picked.sum() - picked.max()),
        "without_top_time_group": float(picked.sum() - per_slot.max()),
        "best_group": float(per_slot.max()),
        "worst_group": float(per_slot.min()),
        "positive_groups": int((per_slot > 0).sum()),
        "max_policy": float(v["net_buy"][mask].max()),
    }


def run():
    p = d.plan()
    folder = d.ROOT / "primary"
    check(ds.digest(folder / "result.json") == PRIOR, "different diagnostic")
    old = d.d.load_json(folder / "result.json")
    check(ds.digest(folder / "predictions.npz") == old["signals"], "changed predictions")
    bundle = ev.controls(p, old["models"], "primary")
    parts = []
    monthly = {}
    for month in p["primary"]:
        bars = d.months(p, old["archive"], month, "primary")
        batch = ev.batches(bars, month + "-01", bundle, p["assets"])
        parts.append(batch)
        monthly[month] = ev.report(subset(batch))["net"]["books"]["signal"]
    full = ev.pool(parts)
    v = full[2]
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        check(
            set(v) == set(saved.files) and all(np.array_equal(a, saved[k]) for k, a in v.items()),
            "reproduction mismatch",
        )
    check(rejected(v).sum() == 125 and not v["net_flag"].any(), "different rejected set")
    out = ROOT / "replay125"
    out.mkdir(exist_ok=False)
    with (out / "cashflows.jsonl").open("xb") as fd:
        report = ev.report(subset(full), fd)
    for key in ("base", "stress"):

        def book(name, key=key):
            return report[name]["books"]["signal"][key]

        check(book("old") == old["results"]["old"]["books"]["signal"][key], "old ledger drift")
        check(
            abs(book("net")["net"] - sum((book(k)["net"] or 0) for k in ("unique", "overlap"))) < 1e-7,
            "split",
        )
    detail = attribution(v)
    check(
        abs(sum(detail["symbols"].values()) - report["net"]["books"]["signal"]["base"]["net"]) < 1e-7,
        "symbol ledger",
    )
    result = {
        "at": ds.ms(),
        "scope": "historical diagnosis only, 25 USDT per ticket, no execution",
        "parent": PRIOR,
        "ledger": ds.digest(out / "cashflows.jsonl"),
        "monthly": monthly,
        "total": report,
        "attribution": detail,
        "code": ds.digest(__file__),
    }
    print("reconciled", ds.save(out / "result.json", result), report["net"]["audit"], flush=True)


if __name__ == "__main__":
    run()
