"""One-shot, read-only holdout for the second GPU learner. Cannot read or write order state."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

import numpy as np

from scripts import spot_shadow_data as ds, spot_shadow_gpu as gpu, spot_shadow_gpu_data as inputs
from scripts import spot_shadow_watch as observer

ROOT = inputs.ROOT / "pilot"
LOCK = "cb249e0cb474d237f26efc4173b1fa94359f62c16bf2383f60de77eceb7008ad"
check = ds.check


def spec():
    path = ROOT / "spec.json"
    check(ds.digest(path) == LOCK, "independent pilot changed")
    q = json.loads(path.read_bytes())
    p = ds.plan()
    check(
        q["train_protocol"] == inputs.PROTOCOL
        and q["base_protocol"] == ds.digest(ds.ROOT / "plan.json")
        and q["before"] == p["future_before"]
        and q["entry_before"] == p["entry_before"]
        and p["future_from"] < q["at"] < q["sample_from"] < q["entry_before"],
        "inconsistent holdout",
    )
    return q, p


def sequences(index, sym, slot):
    """Exactly 62 own and 61 peer observations. Never interpolate a missing close."""
    stack = []
    stamps = []
    for asset, end in ((sym, slot), ("BTCUSDT", slot - 1), ("ETHUSDT", slot - 1)):
        try:
            group = [index[asset, t] for t in range(slot - 61, end + 1)]
        except KeyError:
            return None
        t = np.array([v["time"] for v in group])
        if (np.diff(t) <= 0).any() or (np.diff(t) > 100_000).any():
            return None
        if stamps and ((stamps[0][1:] - t <= 0).any() or (stamps[0][1:] - t > 100_000).any()):
            return None
        stack.append(np.array([v["mid"] for v in group], dtype=np.float64))
        stamps.append(t)
    return stack


def last_input(own, btc, eth):
    check(
        len(own) == 62
        and len(btc) == len(eth) == 61
        and all(np.isfinite(row).all() and np.min(row) > 0 for row in (own, btc, eth)),
        "incomplete context",
    )
    a, b, c = map(np.log, (own, btc, eth))
    m = np.diff(a[-61:]) * 1e4
    rms = float(np.sqrt(np.mean(m**2)))
    refs = [(p, float(np.sqrt(np.mean((np.diff(p) * 1e4) ** 2)))) for p in (b, c)]
    result = []
    for n in inputs.SPANS:
        z = (a[-1] - a[-n - 1]) * 1e4 / (np.sqrt(n) * (rms + 1))
        v = float(np.sqrt(np.mean(m[-n:] ** 2)))
        downside = float(np.sqrt(np.mean(np.minimum(0, m[-n:]) ** 2)))
        result.extend((z, np.log1p(v) / 3, downside / (rms + 1)))
        for prices, vol in refs:
            peer = (prices[-1] - prices[-n - 1]) * 1e4 / (np.sqrt(n) * (vol + 1))
            result.extend((peer, z - peer))
        result.append(v / (rms + 1))
    return np.asarray(result, dtype=np.float32).clip(-8, 8), float(np.clip(np.sqrt(25 + 5 * rms**2), 5, 120))


def forecast(index, keys, weights, alpha):
    out = []
    for sym, k in sorted(keys):
        state = index[sym, k]
        history = sequences(index, sym, k)
        if history is None or not state["trained"] or state["predicted"] is None:
            out.append(dict(symbol=sym, slot=k, source_time=state["time"], skipped=True))
            continue
        x, scale = last_input(*history)
        ret, up, negative, high, adverse, sd = map(
            float, gpu.ensemble(weights, x[None, :], np.array([scale]))[0]
        )
        out.append(
            dict(
                symbol=sym,
                slot=k,
                source_time=state["time"],
                event=state["event"],
                trained=state["trained"],
                raw=state["predicted"],
                estimate=ret * alpha / 1e4,
                p_up=up,
                negative_bp=negative,
                p_above=high,
                p_drawdown=adverse,
                dispersion_bp=sd * alpha,
                sha=hashlib.sha256(x.tobytes()).hexdigest(),
            )
        )
    return out


def weights(q):
    folder = inputs.ROOT / q["model"]
    info, nets = gpu.load(folder)
    check(info["finished"] < q["sample_from"], "late model")
    return nets["candidate"], info["candidate"]["scale"], ds.digest(folder / "model.json")


def observe():
    q, p = spec()
    terms = ROOT / "sealed.jsonl"
    models, alpha, digest = weights(q)
    start, stop = q["sample_from"], q["before"]
    wall, anchor = ds.ms(), time.monotonic()
    check(q["at"] <= wall < start and not terms.exists(), "no restart, late start or backfill")
    seen = set()
    count = 0
    reason = "elapsed"
    with terms.open("xb") as f:
        head = observer.seal(
            f, "", dict(type="lock", at=wall, plan=LOCK, model=digest, script=ds.digest(__file__))
        )
        print("locked forecast-only model", digest[:12], wall, start, stop, flush=True)
        while True:
            at = ds.ms()
            if abs(at - wall - (time.monotonic() - anchor) * 1000) > 1000:
                reason = "wall_clock_jump"
                break
            if at >= stop:
                break
            if at < start:
                time.sleep(min(15, (start - at) / 1000))
                continue
            try:
                status = json.loads((ds.TAPE.parent / "status.json").read_bytes())
                if not observer.alive(status, at, p):
                    reason = "desk_unconfirmed"
                    break
                rows = ds.observations((at // ds.MINUTE - 63) * ds.MINUTE, at + 1)
            except (sqlite3.OperationalError, PermissionError):
                time.sleep(1)
                continue
            index = ds.index_rows(rows, p["assets"])
            fresh = {
                k
                for k, r in index.items()
                if k not in seen and start <= r["time"] <= at and at - r["time"] <= 12000
            }
            if fresh:
                items = forecast(index, fresh, models, alpha)
                saved = ds.ms()
                head = observer.seal(f, head, dict(type="forecast", at=saved, read=at, rows=items))
                published = ds.ms()
                head = observer.seal(f, head, dict(type="published", at=published))
                seen.update(fresh)
                count += sum(
                    not r.get("skipped") and published < stop and published - r["source_time"] <= 12000
                    for r in items
                )
            time.sleep(1.4)
        head = observer.seal(
            f, head, dict(type="end", at=ds.ms(), reason=reason, seen=len(seen), predictions=count)
        )
        os.fsync(f.fileno())
    print(reason, count, head, flush=True)
    return 0 if reason == "elapsed" else 1


if __name__ == "__main__":
    raise SystemExit(observe())
