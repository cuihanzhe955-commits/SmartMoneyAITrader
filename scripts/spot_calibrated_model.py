"""Five-head conditional payoff model, deterministic checkpoint choice and one-ticket policy."""

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_patch_model as patch


def network(torch, encoder=None):
    net = patch.network(torch, encoder=encoder)
    net.head = torch.nn.Linear(net.head.in_features, 5)
    return net


def load(torch, weights):
    net = network(torch)
    net.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()}, strict=True)
    return net.eval()


def loss(torch, out, y):
    # Batches contain complete time slices; compare relative returns within a time slice only.
    if y.shape != (len(out), 4) or out.shape != (len(y), 5) or len(y) % 8:
        raise ValueError("incomplete cross section")
    f = torch.nn.functional
    up = out[:, 0].sigmoid()
    gain, downside = f.softplus(out[:, 3:]).unbind(1)
    mean = up * gain - (1 - up) * downside
    observed = torch.where(y[:, 1] > 0, gain, downside)
    residual = (mean - y[:, 0]).reshape(-1, 8)
    relative = residual - residual.mean(dim=1, keepdim=True)
    return (
        f.binary_cross_entropy_with_logits(out[:, :3], y[:, 1:])
        + 0.5 * f.mse_loss(observed, y[:, 0].abs())
        + 0.5 * residual.square().mean()
        + 0.25 * relative.square().mean()
    )


def decode(outputs):
    logits = np.stack(outputs).astype(np.float64)
    if logits.ndim != 3 or logits.shape[2] != 5 or not logits.shape[1] or not np.isfinite(logits).all():
        raise ValueError("invalid payoff heads")
    probabilities = 1 / (1 + np.exp(-logits[:, :, :3].clip(-80, 80)))
    gain, downside = np.moveaxis(np.logaddexp(0, logits[:, :, 3:]), -1, 0)
    up = probabilities[:, :, 0]
    gross = 150 * (up * gain - (1 - up) * downside)
    if not np.isfinite(gross).all():
        raise ValueError("invalid conditional magnitude")
    direction, win, risk = probabilities.mean(0).T
    return {"pred": gross.mean(0), "sd": gross.std(0), "up": direction, "win": win, "loss": risk}


def assess_epoch(raw, truth, drop):
    actual = {"up": truth > 0, "win": tr.after_cost(truth, tr.SLIP) > 0, "loss": drop}
    metrics = {k: float(np.mean((raw[k] - y) ** 2)) for k, y in actual.items()}
    mae = float(np.abs(raw["pred"] - truth).mean())
    return {"score": mae / 150 + sum(metrics.values()), "mae": mae, "brier": metrics}


def choose_epoch(scores):
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or not 1 <= len(arr) <= 10 or not np.isfinite(arr).all():
        raise ValueError("invalid validation scores")
    return int(np.argmin(arr)) + 1


def calibrate(point, truth):
    x = np.asarray(point, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or y.shape != x.shape or not np.isfinite([x, y]).all():
        raise ValueError("bad calibration rows")
    dx = x - x.mean()
    slope = float(np.clip(np.mean(dx * (y - y.mean())) / (np.mean(dx**2) + 100), 0, 1))
    intercept = float(np.clip(y.mean() - slope * x.mean(), -15, 15))
    return {"slope": slope, "intercept": intercept, "n": len(x)}


def select(pred, risk, eligible):
    pred, risk, allowed = map(np.asarray, (pred, risk, eligible))
    if (
        pred.ndim != 1
        or pred.size == 0
        or pred.size % 8
        or pred.shape != risk.shape
        or pred.shape != allowed.shape
        or allowed.dtype != bool
        or not np.isfinite([pred, risk]).all()
        or ((risk < 0) | (risk > 1)).any()
        or allowed.reshape(-1, 8)[:, [2, 4]].any()
    ):
        raise ValueError("bad opportunities or context mask")
    margin = tr.after_cost(pred, tr.SLIP) - 12.5 * risk
    scores = np.where(allowed, margin, -np.inf).reshape(-1, 8)
    result = np.zeros_like(scores, dtype=bool)
    winner = scores.argmax(1)
    row = np.arange(len(winner))
    result[row, winner] = scores[row, winner] > 0
    return result.ravel()


def attach(v, raw, correction):
    intercept = correction["intercept"]
    slope = correction["slope"]
    if not 0 <= slope <= 1 or not -15 <= intercept <= 15:
        raise ValueError("calibration outside protocol")
    for name in ("raw15", "veto15", "cal15"):
        mask = v["eligible"] & v["old_flag"] if name == "veto15" else v["eligible"]
        m, c = (1, 0) if name == "raw15" else (slope, intercept)
        point = raw["pred"] * m + c
        v[name + "_pred"] = point
        v[name + "_sd"] = m * raw["sd"]
        for key in ("up", "loss", "win"):
            v[name + "_" + key] = raw[key]
        v[name + "_net"] = tr.after_cost(point, tr.SLIP)
        v[name + "_flag"] = select(point, raw["loss"], mask)
