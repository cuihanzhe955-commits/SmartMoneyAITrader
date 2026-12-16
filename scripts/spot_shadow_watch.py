"""Independent, append-only forecasts. Reads a public-price tape, never the account or a network."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
import sqlite3
import statistics
import time

import numpy as np

from scripts import spot_shadow_data as ds
from scripts import spot_shadow_train as trainer

ROOT = ds.ROOT


def secondary(p):
    cfg = json.loads((ROOT / "secondary.json").read_bytes())
    ds.check(
        cfg["parent"] == ds.digest(ROOT / "plan.json")
        and p["locked_at"] <= cfg["locked_at"] < p["future_from"]
        and cfg["permission"] == "diagnostic-only",
        "changed diagnostic registration",
    )
    return cfg


def load_model(folder, p):
    lock = json.loads((folder / "sealed.json").read_bytes())
    ds.check(ds.digest(folder / "model.json") == lock["model"], "model manifest changed")
    spec = json.loads((folder / "model.json").read_bytes())
    ds.check(
        spec["plan"] == ds.digest(ROOT / "plan.json")
        and spec["training_code"] == ds.digest(trainer.__file__)
        and spec["data_code"] == ds.digest(ds.__file__)
        and p["locked_at"] <= spec["started"] <= spec["finished"] <= lock["sealed"] < p["future_from"]
        and spec["device"] == "cuda"
        and spec["scale"] in trainer.SCALES,
        "unsealed model",
    )
    ds.check([r["seed"] for r in spec["members"]] == p["model"]["seeds"], "missing member")
    members = []
    for row in spec["members"]:
        path = folder / f"member-{int(row['seed'])}.npz"
        ds.check(
            path.name == row["file"] and not path.is_symlink() and ds.digest(path) == row["sha256"],
            "member changed",
        )
        with np.load(path, allow_pickle=False) as pack:
            members.append({k: np.array(v, copy=True) for k, v in pack.items()})
    return members, spec["scale"], lock


def shock_state(index, sym, slot, thresholds):
    """Broad weakness is lagged one complete slot. It cannot identify the cause of a move."""
    history = [index[sym, t] for t in range(slot - 16, slot + 1)]
    ret = [(b["mid"] / a["mid"] - 1) * 1e4 for a, b in zip(history, history[1:])]
    spread = [(x["ask"] / x["bid"] - 1) * 1e4 for x in history[1:]]
    flags = []
    if abs(ret[-1]) >= max(
        thresholds["jump_bp"], thresholds["mad_multiple"] * statistics.median(map(abs, ret[:-1]))
    ):
        flags.append("jump")
    if spread[-1] >= max(
        thresholds["spread_bp"], thresholds["spread_multiple"] * statistics.median(spread[:-1])
    ):
        flags.append("spread")
    peers = []
    for asset, t in index:
        if t != slot - 1 or (asset, t - 1) not in index:
            continue
        a, b = index[asset, t - 1], index[asset, t]
        if 0 < b["time"] - a["time"] <= 100_000 and 0 < history[-1]["time"] - b["time"] <= 100_000:
            peers.append((b["mid"] / a["mid"] - 1) * 1e4)
    fall = sum(r <= -thresholds["breadth_bp"] for r in peers)
    if len(peers) < thresholds["min_peers"]:
        flags.append("thin_context")
    elif fall / len(peers) >= thresholds["breadth_fraction"]:
        flags.append("broad_selloff")
    return dict(flags=flags, move_bp=ret[-1], spread_bp=spread[-1], peers=len(peers), falling=fall)


def mix(loss):
    logit = -np.asarray(loss, dtype=np.float64)
    w = np.exp(logit - logit.max())
    return (w / w.sum()).tolist()


class Mentor:
    """Learn only from an earlier sealed cross-section, once every 6 minutes."""

    def __init__(self, p, cfg):
        self.cfg = cfg
        self.first = p["future_from"] // ds.MINUTE
        self.step = cfg["block_minutes"]
        self.next_slot = self.first
        self.past = {}
        self.loss = np.zeros(3, np.float64)
        self.used = 0

    def register(self, item):
        slot = item["slot"]
        if slot >= self.next_slot and (slot - self.first) % self.step == 0:
            key = slot, item["symbol"]
            ds.check(key not in self.past, "duplicate mentor observation")
            self.past[key] = item

    def settle(self, now, fetch):
        updates = []
        while self.next_slot * ds.MINUTE + self.cfg["finalize_ms"] < now:
            k = self.next_slot
            end = k * ds.MINUTE + self.cfg["finalize_ms"]
            outcomes = list(fetch(k, end))
            ds.check(len({r[0] for r in outcomes}) == len(outcomes), "duplicate mentor label")
            costs = []
            for sym, y, label_time in sorted(outcomes):
                forecast = self.past.get((k, sym))
                if forecast is None:
                    continue
                ds.check(
                    end < now
                    and forecast["source_time"] + 300_000 <= label_time < end
                    and forecast["sealed_at"] < label_time
                    and math.isfinite(y),
                    "noncausal target",
                )
                estimates = np.array([forecast["tcn"], forecast["raw"], 0.0])
                costs.append(np.minimum(1.0, np.abs(estimates - y) * 1e4 / self.cfg["loss_bp"]))
            enough = len(costs) >= self.cfg["min_group"]
            if enough:
                self.loss += self.cfg["temperature"] * np.mean(costs, axis=0)
                self.used += 1
            updates.append(dict(slot=k, end=end, n=len(costs), used=enough, weights=mix(self.loss)))
            self.next_slot += self.step
        return updates


def matured(slot, limit):
    """Project only one completed training group. No futures or private tables are opened."""
    raw = ds.observations(slot * ds.MINUTE, (slot + 1) * ds.MINUTE, training=True)
    return [
        (r["sym"], r["actual"], r["at"])
        for r in raw
        if r["status"] == "scored" and r["at"] < limit and ds.phase(r, limit, limit) == "adapt"
    ]


def observations(index, keys, members, scale, thresholds, weights):
    tasks, x, absent = [], [], []
    for sym, slot in sorted(keys):
        row = index[sym, slot]
        a = ds.context(index, sym, slot)
        if a is None or not row["trained"] or row["predicted"] is None:
            absent.append([sym, slot])
            continue
        ds.check(math.isfinite(row["predicted"]) and abs(row["predicted"]) <= 0.02, "invalid incumbent")
        tasks.append(row)
        x.append(a)
    if not x:
        return [], absent
    values, sd = trainer.predict(members, np.stack(x))
    result = []
    for row, seq, panel, scatter in zip(tasks, x, values, sd, strict=True):
        s, k = row["sym"], row["slot"]
        bp, up, risk, tail = map(float, panel)
        tcn = scale * bp / 1e4
        routed = weights[0] * tcn + weights[1] * row["predicted"]
        state = shock_state(index, s, k, thresholds)
        result.append(
            dict(
                symbol=s,
                slot=k,
                source_time=row["time"],
                source_event=row["event"],
                trained=row["trained"],
                raw=row["predicted"],
                tcn=tcn,
                adaptive=routed,
                p_up=up,
                down_bp=risk,
                p_tail=tail,
                disagreement_bp=scale * float(scatter),
                shock=state,
                x_sha256=hashlib.sha256(seq.tobytes()).hexdigest(),
            )
        )
    return result, absent


def alive(status, now, p):
    v = status.get("demo_service", {})
    return (
        status.get("running") is True
        and status.get("pid") == p["desk"]
        and v.get("phase") == "running"
        and all(
            type(t) is int and -1_000 <= now - t <= limit
            for t, limit in (
                (status.get("ts"), 20_000),
                (v.get("last_step"), 30_000),
                (v.get("last_check"), 90_000),
            )
        )
    )


def seal(f, previous, record):
    msg = ds.encode(dict(previous=previous, record=record))
    f.write(msg + b"\n")
    f.flush()
    os.fsync(f.fileno())
    return hashlib.sha256(msg).hexdigest()


def run(model_dir):
    ds.check(model_dir == "reviewed", "only the reviewed weights can run in this holdout")
    p = ds.plan()
    cfg = secondary(p)
    members, scale, lock = load_model(ROOT / model_dir, p)
    observer = ROOT / "predictions.jsonl"
    status = ds.TAPE.parent / "status.json"
    first, finish = p["future_from"], p["future_before"]
    ds.check(ds.ms() < first and not observer.exists(), "start before the holdout only; no restart/backfill")
    tally = Counter()
    mentor = Mentor(p, cfg)
    seen = set()
    wall, start = ds.ms(), time.monotonic()
    with observer.open("xb") as f:
        prev = seal(
            f,
            "",
            dict(
                type="lock",
                at=wall,
                model=lock,
                folder=model_dir,
                code=ds.digest(__file__),
                primary=ds.digest(ROOT / "plan.json"),
                secondary=ds.digest(ROOT / "secondary.json"),
            ),
        )
        print("read-only observer ready", wall, "until", finish, flush=True)
        end = "elapsed"
        while True:
            stamp = ds.ms()
            if abs(stamp - wall - 1e3 * (time.monotonic() - start)) > 1000:
                end = "clock_jump"
                break
            if stamp >= finish:
                break
            if stamp < first:
                time.sleep(min(10.0, (first - stamp) / 1000))
                continue
            try:
                service = json.loads(status.read_bytes())
                if not alive(service, stamp, p):
                    end = "desk_unconfirmed"
                    break
                current = stamp // ds.MINUTE
                rows = ds.observations((current - ds.WIDTH - 3) * ds.MINUTE, stamp + 1)
                changes = mentor.settle(stamp, matured)
            except (sqlite3.OperationalError, PermissionError):
                tally["read_gap"] += 1
                time.sleep(1)
                continue
            index = ds.index_rows(rows, p["assets"])
            fresh = {
                k
                for k, r in index.items()
                if first <= r["time"] < finish and 0 <= stamp - r["time"] <= 12_000 and k not in seen
            }
            if fresh or changes:
                w = mix(mentor.loss)
                forecasts, absent = observations(index, fresh, members, scale, cfg["shocks"], w)
                saved = ds.ms()
                usable = [a for a in forecasts if saved < finish and 0 <= saved - a["source_time"] <= 12000]
                tally.update(issued=len(usable), gaps=len(absent), late=len(forecasts) - len(usable))
                prev = seal(
                    f,
                    prev,
                    dict(
                        type="forecast",
                        at=saved,
                        read=stamp,
                        weights=w,
                        updates=changes,
                        skipped=absent,
                        rows=usable,
                    ),
                )
                published = ds.ms()
                prev = seal(f, prev, dict(type="published", at=published))
                for row in usable:
                    if published < finish and 0 <= published - row["source_time"] <= 12000:
                        mentor.register({**row, "sealed_at": published})
                seen.update(fresh)
            time.sleep(1.2)
        key = seal(f, prev, dict(type="end", at=ds.ms(), reason=end, counts=dict(tally), learned=mentor.used))
    print(end, dict(tally), "learned", mentor.used, key, flush=True)
    return 0 if end == "elapsed" else 1


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="reviewed")
    opts = ap.parse_args()
    ds.check(opts.model.isascii() and opts.model.replace("-", "").isalnum(), "invalid run name")
    raise SystemExit(run(opts.model))
