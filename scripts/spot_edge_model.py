"""Warm start frozen flow encoders. Targets and realized costs are never input features."""

from __future__ import annotations

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_netprofit_train as tr

check = store.require
WIDTH = 8


def targets(rows):
    y, scale, stamp, drop = (np.asarray(rows[k]) for k in ("truth", "scale", "stamp", "drop"))
    check(
        y.ndim == 1
        and len(y) > 0
        and len(y) % WIDTH == 0
        and all(x.shape == y.shape and np.isfinite(x).all() for x in (scale, stamp, drop, y))
        and np.all((scale >= 5) & (scale <= 600))
        and np.all((drop == 0) | (drop == 1)),
        "invalid training rows",
    )
    blocks = stamp.reshape(-1, WIDTH)
    check(np.all(blocks[:, :1] == blocks) and np.all(np.diff(blocks[:, 0]) > 0), "invalid group chronology")
    market = np.repeat(y.astype(np.float64).reshape(-1, WIDTH)[:, [2, 4]].mean(1), WIDTH)
    continuous = np.column_stack([market, y - market, y]) / scale[:, None]
    return np.column_stack([continuous.clip(-6, 6), y > 0, tr.after_cost(y, tr.SLIP) > 0, drop]).astype(
        np.float32
    )


def network(torch, weights):
    nn = torch.nn
    model = nn.Sequential(nn.Linear(144, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 6))
    with torch.no_grad():
        for k, param in model.named_parameters():
            if k.startswith(("0.", "2.")):
                param.copy_(torch.from_numpy(weights[k]))
    return model


def loss(torch, raw, y):
    fn = torch.nn.functional
    robust = fn.smooth_l1_loss(raw[:, :3], y[:, :3], beta=0.8)
    bce = fn.binary_cross_entropy_with_logits(raw[:, 3:], y[:, 3:])
    point = 0.5 * (raw[:, 0] + raw[:, 1] + raw[:, 2])
    direct = fn.smooth_l1_loss(point, y[:, 2], beta=0.8)
    # Compare residual returns per contemporaneous group. No random pairs
    # across timestamps, even in an incomplete final minibatch.
    pred = raw[:, 1].reshape(-1, WIDTH)
    obs = y[:, 1].reshape(-1, WIDTH)
    ranking = -(fn.softmax(obs, dim=1) * fn.log_softmax(pred, dim=1)).sum(1).mean()
    return robust + 0.5 * direct + 1.2 * bce + 0.3 * ranking


def decode(raw, scale):
    raw = np.asarray(raw, np.float64)
    check(
        raw.ndim == 3
        and len(raw)
        and raw.shape[1:] == (len(scale), 6)
        and np.isfinite(raw).all()
        and np.all((scale >= 5) & (scale <= 600)),
        "invalid predictions",
    )
    macro, residual, direct = raw[:, :, :3].clip(-6, 6).transpose(2, 0, 1)
    point = 0.5 * ((macro + residual).clip(-6, 6) + direct) * scale
    prob = (1 / (1 + np.exp(-raw[:, :, 3:].clip(-45, 45)))).mean(0)
    return {
        "pred": point.mean(0),
        "sd": point.std(0),
        "up": prob[:, 0],
        "win": prob[:, 1],
        "loss": prob[:, 2],
    }


def correction(raw, rows, eligible):
    # Each non-overlapping calibration time carries equal weight. Do not use
    # realized results to select positions or choose cutoffs.
    y = rows["truth"]
    stamps = rows["stamp"].reshape(-1, 8)
    check(
        np.array_equal(stamps, np.repeat(stamps[:, :1], 8, 1))
        and (np.diff(stamps[:, 0]) >= 14_400_000).all(),
        "overlap",
    )
    check(
        eligible.shape == y.shape and eligible.dtype == bool and np.all(eligible.reshape(-1, 8).sum(1) == 6),
        "invalid cohort",
    )
    errors = (y - raw["pred"])[eligible].reshape(-1, 6).mean(1)
    value = float((errors.sum() / (len(errors) + 128)).clip(-30, 30))
    check(np.isfinite(value), "nonfinite adjustment")
    return value


def select(raw, bias, eligible):
    check(
        eligible.ndim == 1
        and len(eligible) > 0
        and len(eligible) % 8 == 0
        and eligible.dtype == bool
        and abs(bias) <= 30
        and all(
            raw[k].shape == eligible.shape and np.isfinite(raw[k]).all()
            for k in ("pred", "sd", "up", "win", "loss")
        )
        and np.all(raw["sd"] >= 0)
        and all(((raw[k] >= 0) & (raw[k] <= 1)).all() for k in ("up", "win", "loss")),
        "invalid risk or forecast",
    )
    pred = raw["pred"] + bias
    net = tr.after_cost(pred, tr.SLIP)
    stress = tr.after_cost(pred, 2 * tr.SLIP)
    buffer = 12.5 * raw["loss"] + 0.25 * raw["sd"]
    qualified = eligible & (raw["win"] > 0.5) & (stress > buffer)
    values = np.where(qualified, stress - buffer, -np.inf).reshape(-1, 8)
    indices = np.argsort(-values, axis=1, kind="stable")[:, :2]
    keep = np.zeros_like(values, dtype=bool)
    np.put_along_axis(keep, indices, True, axis=1)
    flag = qualified & keep.ravel()
    check((net[flag] > 0).all() and not np.any(flag & ~eligible), "cost or universe bypass")
    return dict(raw, pred=pred, net=net, stress=stress, buffer=buffer, flag=flag)


def investible(size):
    check(size > 0 and size % 8 == 0, "incomplete decision block")
    return np.tile(np.array([True, True, False, True, False, True, True, True]), size // 8)
