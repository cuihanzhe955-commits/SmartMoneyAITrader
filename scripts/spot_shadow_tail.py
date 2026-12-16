"""Closed-minute downside model. Separate from the running desk, its models and orders."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass

import numpy as np

from scripts import spot_shadow_data as ds
from scripts import spot_shadow_tail_data as source
from scripts.spot_shadow_train import Capacity

ROOT = source.ROOT
MODES = ("incidence", "rms15", "neural")


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    rms: np.ndarray
    asset: np.ndarray
    hit: np.ndarray
    shock: np.ndarray
    day: np.ndarray
    minute: np.ndarray


def features(closes, spec, month):
    """Target is the next five closes. Neither the target nor a future scale enter x."""
    n, count = closes.shape
    ds.check(
        count == len(spec["assets"]) and n >= 66 and np.isfinite(closes).all() and (closes > 0).all(),
        "invalid close panel",
    )
    t = np.arange(60, n - 5, 5)
    returns = (closes[1:] / closes[:-1] - 1.0) * 1e4
    past = returns[t[:, None] - np.arange(60, 0, -1)]
    state = []
    btc = spec["assets"].index("BTCUSDT")
    for span in (1, 5, 15, 60):
        ret = (closes[t] / closes[t - span] - 1) * 1e4
        history = past[:, -span:]
        rms = np.sqrt(np.mean(history**2, axis=1))
        if span == 15:
            baseline = rms
        state.extend([ret, rms, np.minimum(history, 0).min(axis=1)])
        breadth = (ret <= -12).mean(axis=1)
        for other in (ret.mean(axis=1), ret.std(axis=1), breadth, ret[:, btc]):
            state.append(np.broadcast_to(other[:, None], ret.shape))
    ids = np.broadcast_to(np.arange(count), (len(t), count)).ravel()
    x = np.column_stack([np.stack(state, axis=2).reshape(len(ids), -1), np.eye(count)[ids]])
    upcoming = closes[t[:, None] + np.arange(1, 6)]
    reached = upcoming <= closes[t, None, :] * (1 - spec["bps"] / 1e4)
    hit = reached.any(axis=1).ravel()
    immediate = reached[:, 0].ravel()
    minute = t.repeat(count)
    return Panel(
        x,
        baseline.ravel(),
        ids,
        hit,
        immediate,
        int(month.replace("-", "")) * 100 + minute // 1440 + 1,
        minute,
    )


def collect(months, spec):
    panels = [features(source.panel(m, spec), spec, m) for m in months]
    return Panel(*(np.concatenate([getattr(p, name) for p in panels]) for name in Panel.__annotations__))


def standardize(x, mean, std):
    return np.clip((x - mean) / np.maximum(std, 1e-6), -8, 8).astype(np.float32)


def predict(members, x):
    predictions = []
    for net in members:
        h = x
        for layer in ("0", "2", "4"):
            h = h @ net[layer + ".weight"].T + net[layer + ".bias"]
            if layer != "4":
                h = h / (1.0 + np.exp(-np.clip(h, -70, 70)))
        predictions.append(1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -70, 70))))
    result = np.mean(np.stack(predictions).astype(np.float64), axis=0)
    ds.check(result.shape == (len(x),) and np.isfinite(result).all(), "invalid risk predictions")
    return result


def calibrate(y, s):
    ds.check(len(s) == len(y) and len(s) >= 100 and np.isfinite(s).all(), "invalid calibration data")
    edges = np.quantile(s, np.arange(1, 10) / 10)
    bins = np.searchsorted(edges, s, side="right")
    n = np.bincount(bins, minlength=10)
    hits = np.bincount(bins, weights=y, minlength=10)
    # Empty tied bins are never used by the frozen calibration window. Keep smoothing explicit.
    return dict(
        edge=edges.tolist(),
        prob=((hits + 1) / (n + 2)).tolist(),
        counts=n.tolist(),
        hits=hits.astype(int).tolist(),
        limit=float(np.quantile(s, 0.95)),
    )


def estimate(cal, s):
    bins = np.searchsorted(cal["edge"], s, side="right")
    return np.asarray(cal["prob"])[bins], s >= cal["limit"]


def settings(data, raw, count):
    config = []
    for i in range(count):
        rows = data.asset == i
        y = data.hit[rows]
        config.append(
            dict(
                incidence=float((y.sum() + 1) / (len(y) + 2)),
                rms15=calibrate(y, data.rms[rows]),
                neural=calibrate(y, raw[rows]),
            )
        )
    return config


def compare(data, raw, config):
    n = len(data.hit)
    outputs = {k: (np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n)) for k in MODES}
    ds.check(np.array_equal(np.unique(data.asset), np.arange(len(config))), "asset universe")
    for i, cfg in enumerate(config):
        mask = data.asset == i
        outputs["incidence"][0][mask] = outputs["incidence"][2][mask] = cfg["incidence"]
        for k, s in (("neural", raw), ("rms15", data.rms)):
            prob, flag, rank = outputs[k]
            rank[mask] = s[mask]
            prob[mask], flag[mask] = estimate(cfg[k], s[mask])
    return outputs


def ap(y, rank):
    """Average precision with equal scores processed as a single threshold."""
    if not y.any():
        return None
    order = np.argsort(-rank, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(rank[order]) != 0), len(rank) - 1]
    tp = np.cumsum(y[order])[ends]
    return float(np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / tp[-1])


def summary(y, immediate, values):
    prob, alarm, rank = values
    ds.check(
        len(y) > 0
        and len(y) == len(prob) == len(alarm) == len(rank) == len(immediate)
        and ((prob > 0) & (prob < 1)).all()
        and np.isfinite(rank).all()
        and not (immediate & ~y).any(),
        "risk data mismatch",
    )
    alerts = int(alarm.sum())
    hits = int(y.sum())
    caught = int((y & alarm).sum())
    immediate_count = int(immediate.sum())
    early = int((immediate & alarm).sum())
    fp = alerts - caught
    return dict(
        n=len(y),
        hits=hits,
        alerts=alerts,
        caught=caught,
        missed=hits - caught,
        false_positives=fp,
        alert_rate=alerts / len(y),
        precision=caught / alerts if alerts else None,
        recall=caught / hits if hits else None,
        false_positive_rate=fp / (len(y) - hits) if len(y) > hits else None,
        immediate=immediate_count,
        immediate_caught=early,
        immediate_missed=immediate_count - early,
        mean_p=float(prob.mean()),
        brier=float(((prob - y) ** 2).mean()),
        log_loss=float(-np.where(y, np.log(prob), np.log1p(-prob)).mean()),
        raw_ap=ap(y, rank),
    )


def paired_days(y, prob, base, days):
    keys, group = np.unique(days, return_inverse=True)
    diff = (prob - y) ** 2 - (base - y) ** 2
    changes = np.bincount(group, weights=diff) / np.bincount(group)
    rng = np.random.default_rng(414)
    replicates = rng.choice(changes, (5000, len(changes))).mean(axis=1)
    return dict(
        n=len(keys),
        delta=float(changes.mean()),
        bounds=np.quantile(replicates, [0.025, 0.975]).tolist(),
        improved=int((changes < 0).sum()),
    )


def verdict(months, combined, paired):
    reasons = []
    for tag, results in months.items():
        a = results["neural"]
        if a["hits"] < 50:
            reasons.append(tag + ":few_events")
        if not all(a["brier"] < results[k]["brier"] for k in ("incidence", "rms15")):
            reasons.append(tag + ":brier")
        if a["false_positive_rate"] is None or max(a["alert_rate"], a["false_positive_rate"]) > 0.08:
            reasons.append(tag + ":alert_load")
    for k in ("precision", "recall"):
        a, b = combined["neural"][k], combined["rms15"][k]
        if a is None or b is None or a < b:
            reasons.append("pooled:" + k)
    if paired["bounds"][1] >= 0:
        reasons.append("uncertain_brier")
    return dict(eligible_for_risk_research=not reasons, failed=reasons, execution="never")


def train_gpu(spec, x, truth, out):
    from scripts.weekly_learning_model import gpu_room

    room = Capacity(gpu_room)
    room.poll(force=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    ds.check(torch.cuda.is_available(), "CUDA required")
    torch.cuda.set_per_process_memory_fraction(0.10)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    xx = torch.from_numpy(x).to("cuda")
    yy = torch.from_numpy(truth.astype(np.float32)).to("cuda")
    records = []
    members = []
    for seed in spec["seeds"]:
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 24),
            torch.nn.SiLU(),
            torch.nn.Linear(24, 12),
            torch.nn.SiLU(),
            torch.nn.Linear(12, 1),
        ).to("cuda")
        optimizer = torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(spec["epochs"]):
            for i, ix in enumerate(torch.randperm(len(xx), device="cuda").split(spec["batch"])):
                if i % 8 == 0:
                    torch.cuda.synchronize()
                    room.poll()
                    time.sleep(0.004)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(xx[ix]).squeeze(1), yy[ix])
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(net(xx[:1024])).cpu().numpy().ravel()
        member = {name: value.cpu().numpy() for name, value in net.state_dict().items()}
        gap = float(np.abs(probabilities - predict([member], x[:1024])).max())
        ds.check(gap < 1e-5, "portable model verification failed")
        f = out / f"member-{seed}.npz"
        with f.open("xb") as dest:
            np.savez(dest, **member)
        members.append(member)
        records.append(dict(seed=seed, sha256=ds.digest(f), max_gap=gap))
        print("trained", seed, f.name, round(gap, 9), flush=True)
    return members, dict(
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        members=records,
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
        paused=room.paused,
        checks=len(room.snapshots),
    )


def fingerprints():
    return {
        k: ds.digest(f)
        for k, f in (
            ("risk", __file__),
            ("reader", source.__file__),
            ("protocol", ROOT / "blind.json"),
            ("clarification", ROOT / "index-clarification.json"),
        )
    }


def train(out):
    started = ds.ms()
    spec = source.plan()
    ds.check(len(spec["seeds"]) == 3, "model protocol")
    out.mkdir(exist_ok=False)
    dev = collect(spec["train"], spec)
    cal = collect(spec["cal"], spec)
    ds.check(dev.day.max() < cal.day.min(), "overlapping study months")
    mean, std = dev.x.mean(axis=0), dev.x.std(axis=0)
    members, receipt = train_gpu(spec, standardize(dev.x, mean, std), dev.hit, out)
    raw = predict(members, standardize(cal.x, mean, std))
    config = settings(cal, raw, len(spec["assets"]))
    meta = dict(
        started=started,
        ended=ds.ms(),
        train_n=len(dev.hit),
        cal_n=len(cal.hit),
        mean=mean.tolist(),
        std=std.tolist(),
        config=config,
        frozen=fingerprints(),
        gpu=receipt,
    )
    print("sealed", ds.save(out / "model.json", meta), flush=True)


def load(out, spec):
    model = json.loads((out / "model.json").read_bytes())
    ds.check(model["frozen"] == fingerprints(), "risk protocol or code changed")
    ds.check([x["seed"] for x in model["gpu"]["members"]] == spec["seeds"], "member count")
    members = []
    for member in model["gpu"]["members"]:
        file = out / f"member-{member['seed']}.npz"
        ds.check(ds.digest(file) == member["sha256"], "changed risk member")
        with np.load(file, allow_pickle=False) as archive:
            members.append(dict(archive))
    return model, members


def evaluate(out):
    spec = source.plan()
    model, members = load(out, spec)
    data = collect(spec["blind"], spec)
    raw = predict(members, standardize(data.x, np.asarray(model["mean"]), np.asarray(model["std"])))
    candidates = compare(data, raw, model["config"])

    def subset(mask):
        return {
            k: summary(data.hit[mask], data.shock[mask], tuple(a[mask] for a in arr))
            for k, arr in candidates.items()
        }

    monthly = {month: subset(data.day // 100 == int(month.replace("-", ""))) for month in spec["blind"]}
    assets = {sym: subset(data.asset == i) for i, sym in enumerate(spec["assets"])}
    combined = subset(np.ones(len(raw), dtype=bool))
    paired = paired_days(data.hit, candidates["neural"][0], candidates["rms15"][0], data.day)
    gate = verdict(monthly, combined, paired)
    ledger = dict(asset=data.asset, minute=data.minute, date=data.day, tail=data.hit, first=data.shock)
    for key, cols in candidates.items():
        for field, col in zip(("prob", "alert", "raw"), cols):
            ledger[key + "_" + field] = col
    digest = hashlib.sha256()
    for k, v in sorted(ledger.items()):
        digest.update(k.encode() + np.ascontiguousarray(v).tobytes())
    result = dict(
        archive_sha256=ds.digest(ROOT / "archives.json"),
        model_sha256=ds.digest(out / "model.json"),
        days=paired,
        logical_rows_sha256=digest.hexdigest(),
        monthly=monthly,
        pooled=combined,
        assets=assets,
        gate=gate,
    )
    return result, ledger


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["train", "score", "recheck"])
    parser.add_argument("--folder", default="frozen")
    args = parser.parse_args()
    ds.check(args.folder.isascii() and args.folder.isalnum() and len(args.folder) < 32, "local model name")
    out = ROOT / args.folder
    ds.check(not out.is_symlink() and out.resolve().parent == ROOT.resolve(), "model directory")
    if args.operation == "train":
        train(out)
        return
    result, ledger = evaluate(out)
    if args.operation == "score":
        with (out / "observations.npz").open("xb") as fp:
            np.savez_compressed(fp, **ledger)
        ds.save(out / "score.json", result)
    else:
        ds.check((out / "score.json").read_bytes() == ds.encode(result), "score mismatch")
        with np.load(out / "observations.npz", allow_pickle=False) as stored:
            ds.check(
                sorted(stored.files) == sorted(ledger)
                and all(np.array_equal(stored[k], v) for k, v in ledger.items()),
                "row mismatch",
            )
    print(args.operation, result["gate"], result["logical_rows_sha256"], flush=True)


if __name__ == "__main__":
    run()
