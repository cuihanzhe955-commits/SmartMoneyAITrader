"""Offline four-hour regime mixture. The policy can only withhold a frozen control trade."""

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_patch_model as patch
from scripts import spot_tail_model as tail
from scripts.spot_model_store import require

WIDTH = 174
WEIGHT = 3.0
BOUNDARY = 50.0
EXTREME = 300.0


def inputs(raw, norm):
    """Pack each 24h prefix once. Cross-symbol reductions are strictly within one timestamp."""
    raw = np.ascontiguousarray(raw)
    require(
        raw.ndim == 3
        and raw.shape[1:] == (24, 6)
        and len(raw) > 0
        and len(raw) % 8 == 0
        and np.isfinite(raw).all(),
        "bad patch grid",
    )
    base, scale = tail.inputs(raw, norm)
    r, vol, _, _, quote, imb = raw.transpose(2, 0, 1).astype(np.float64)
    n = len(r)
    panel = r.reshape(-1, 8, 24)
    majors = panel[:, [2, 4]]
    btc, eth = majors[:, 0], majors[:, 1]
    broad = majors.mean(1)

    def last(a, h):
        return a[..., -h:].sum(-1)

    def rms(a, h):
        return np.sqrt(np.square(a[..., -h:]).mean(-1))

    four = last(panel, 4)
    acceleration = last(broad, 1) - (last(broad, 4) - last(broad, 1)) / 3
    market = np.column_stack(
        (
            last(broad, 1) / 75,
            last(broad, 4) / 150,
            last(broad, 12) / 250,
            last(broad, 24) / 350,
            acceleration / 75,
            (last(btc, 4) - last(eth, 4)) / 150,
            rms(broad, 4) / 100,
            np.log((rms(broad, 4) + 10) / (rms(broad, 24) + 10)),
            (panel[:, :, -1] < 0).mean(1),
            (four < 0).mean(1),
            four.std(1) / 150,
            imb.reshape(-1, 8, 24)[:, :, -1].mean(1) * 5,
        )
    )
    # Magnitude, reversal since the latest hourly high, and buyer/seller pressure.
    path = np.cumsum(r, axis=1)
    relative = r - np.repeat(broad, 8, axis=0)
    local = np.column_stack(
        (
            (last(r, 4) - last(r, 1)) / (3 * scale),
            (path[:, -1] - path[:, -5:].max(1)) / scale,
            (path[:, -1] - path.max(1)) / scale,
            last(relative, 1) / scale,
            (last(relative, 1) - (last(relative, 4) - last(relative, 1)) / 3) / scale,
            (imb[:, -1] - imb[:, -4:-1].mean(1)) * 5,
            # Separate the latest volume surprise from the earlier 23-hour baseline.
            quote[:, -1] - quote[:, :-1].mean(1),
            np.log((vol[:, -1] + 1) / (vol[:, -4:].mean(1) + 1)),
        )
    )
    x = np.column_stack(
        (
            base[:, :, :6].reshape(n, -1),
            base[:, 0, 6:],
            market.repeat(8, 0).clip(-12, 12),
            local.clip(-12, 12),
        )
    ).astype(np.float32)
    require(x.shape == (n, WIDTH) and np.isfinite(x).all(), "nonfinite model features")
    return np.ascontiguousarray(x), scale


def environment(y):
    y = np.asarray(y, dtype=np.float64)
    require(
        y.ndim == 1 and len(y) > 0 and len(y) % 8 == 0 and np.isfinite(y).all(),
        "incomplete market labels",
    )
    broad = y.reshape(-1, 8)[:, [2, 4]].mean(1)
    return np.where(broad < -BOUNDARY, 0, np.where(broad > BOUNDARY, 2, 1)).repeat(8)


def labels(y, draw, s, drop, state):
    require(
        state.shape == y.shape and np.isin(state, [0, 1, 2]).all(), "bad market class"
    )
    return np.column_stack((tail.labels(y, draw, s, drop), state)).astype(np.float32)


def network(torch, encoder=None):
    nn = torch.nn

    class MarketExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence = patch.network(torch, encoder=encoder)
            self.sequence.head = nn.Identity()
            self.market = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 3))
            self.out = nn.Sequential(
                nn.Linear(32 + 30, 64),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(64, 48),
                nn.SiLU(),
                nn.Linear(48, 12),
            )

        def forward(self, x):
            seq = self.sequence(x[:, :144].reshape(-1, 24, 6))
            # The gate sees only historical common features. The true class is never an input.
            return torch.cat(
                (self.market(x[:, 154:166]), self.out(torch.cat((seq, x[:, 144:]), 1))),
                1,
            )

    return MarketExperts()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(v) for k, v in weights.items()}, strict=True
    )
    return net.eval()


def loss(torch, z, y):
    require(
        z.shape == (len(y), 15) and y.shape == (len(z), 9) and len(y) % 8 == 0,
        "grouped outcomes required",
    )
    f = torch.nn.functional
    # Forecast gross return with three state-specific heads. Include a soft forecast loss
    # to train the prediction used at inference, not just the oracle-routed expert.
    state = y[:, 8].long()
    pred = (z[:, :3].softmax(1) * z[:, 3:6]).sum(1)
    realized_expert = z[:, 3:6].gather(1, state[:, None]).flatten()
    truth = y[:, 0]
    amplitude, adverse, q90, excess = f.softplus(z[:, 6:10]).unbind(1)
    tail_logit = z[:, 13]
    # Oversample via the loss only; undo the log-odds offset BEFORE calibration.
    bce = f.binary_cross_entropy_with_logits(tail_logit, y[:, 4], reduction="none")
    e = y[:, 6] - q90
    return (
        f.cross_entropy(z[:, :3], state) * 0.45
        + f.smooth_l1_loss(realized_expert, truth) * 0.55
        + f.smooth_l1_loss(pred, truth) * 0.7
        + 0.15 * f.mse_loss(pred, truth)
        + f.smooth_l1_loss(amplitude, truth.abs()) * 0.6
        + f.smooth_l1_loss(adverse, y[:, 6]) * 0.5
        + torch.maximum(0.90 * e, -0.10 * e).mean() * 0.45
        + f.smooth_l1_loss(excess, y[:, 7]) * 0.45
        + f.binary_cross_entropy_with_logits(z[:, 10:13], y[:, 1:4]) * 0.6
        + (bce * (1 + (WEIGHT - 1) * y[:, 4])).mean() * 0.75
        + f.binary_cross_entropy_with_logits(z[:, 14], y[:, 5]) * 0.25
    )


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def decode(outputs, s):
    z = np.stack(outputs).astype(np.float64)
    require(
        z.ndim == 3
        and z.shape[1:] == (len(s), 15)
        and s.ndim == 1
        and (s > 0).all()
        and np.isfinite(s).all()
        and np.isfinite(z).all(),
        "bad output tensor",
    )
    prob = np.exp(z[:, :, :3] - z[:, :, :3].max(axis=2, keepdims=True))
    prob /= prob.sum(2, keepdims=True)
    ret = (prob * z[:, :, 3:6]).sum(2) * s
    mag, adverse, q90, excess = np.moveaxis(np.logaddexp(0, z[:, :, 6:10]), 2, 0) * s
    up, win, dip = np.moveaxis(sigmoid(z[:, :, 10:13]), 2, 0)
    extreme = sigmoid(z[:, :, 13] - np.log(WEIGHT))
    fields = {
        "pred": ret,
        "magnitude": mag,
        "adverse": adverse,
        "q90": q90,
        "excess": excess,
        "up": up,
        "win": win,
        "loss": dip,
        "extreme": extreme,
        "crash": sigmoid(z[:, :, 14]),
        "bear": prob[:, :, 0],
        "neutral": prob[:, :, 1],
        "bull": prob[:, :, 2],
    }
    out = {k: v.mean(0) for k, v in fields.items()}
    out["sd"] = ret.std(0)
    out["extreme"] = np.minimum(out["loss"], out["extreme"])
    return out


def metrics(raw, rows):
    _, s, y, draw, _, _, regime = rows
    event = draw >= EXTREME - 1e-9
    v = np.column_stack([raw[k] for k in ("bear", "neutral", "bull")])
    require(
        len(y) == len(v) and np.isfinite(v).all() and np.allclose(v.sum(1), 1),
        "invalid state probabilities",
    )
    state_brier = np.square(v - np.eye(3)[regime]).sum(1).mean()
    tail_brier = np.square(raw["extreme"] - event).mean()
    mae = np.abs(raw["pred"] - y)
    abs_error = np.abs(raw["magnitude"] - np.abs(y))
    path_error = np.abs(raw["adverse"] - draw)
    pin = draw - raw["q90"]
    q = np.maximum(0.9 * pin, -0.1 * pin)
    rank = (
        np.mean((mae + 0.45 * abs_error + 0.25 * path_error + 0.5 * q) / s)
        + 3 * tail_brier
        + 0.4 * state_brier
    )
    return {
        "score": float(rank),
        "mae_bp": float(mae.mean()),
        "mae_abs_bp": float(abs_error.mean()),
        "path_mae_bp": float(path_error.mean()),
        "q90_pinball_bp": float(q.mean()),
        "state_brier": float(state_brier),
        "state_accuracy": float((v.argmax(1) == regime).mean()),
        "tail_brier": float(tail_brier),
        "n": len(y),
        "events": int(event.sum()),
    }


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def calibrate(raw, rows):
    _, s, y, draw, drop, _, state = rows
    bands = tail.calibrate(raw, y, draw, drop, s)
    # Bias by volatility, with 256 pseudo-observations a priori. A single probability
    # intercept is estimated on the separate calibration dates, not on the test set.
    target = ((draw >= EXTREME - 1e-9).sum() + 256 * raw["extreme"].mean()) / (
        len(y) + 256
    )
    logits = logit(raw["extreme"])
    lo, hi = -4.0, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if sigmoid(logits + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return {
        "bands": bands,
        "odds_shift": (hi + lo) / 2,
        "market_prior": (np.bincount(state, minlength=3) / len(state)).tolist(),
        "tail_prior": float((draw >= EXTREME - 1e-9).mean()),
        "q90_adjustment": float(np.quantile((draw - raw["q90"]) / s, 0.9)),
        "magnitude_ratio": float(
            np.clip(np.abs(y).mean() / raw["magnitude"].mean(), 0.5, 2)
        ),
    }


def adjust(raw, s, cal):
    bands = cal["bands"]
    b = tail.band(s)
    gross = raw["pred"] + s * np.asarray([v["residual"] for v in bands])[b]
    dip = np.clip(raw["loss"] + np.asarray([v["drop"] for v in bands])[b], 0, 1)
    ext = np.minimum(dip, sigmoid(logit(raw["extreme"]) + cal["odds_shift"]))
    return {
        **raw,
        "pred": gross,
        "loss": dip,
        "extreme": ext,
        "q90": np.maximum(0, raw["q90"] + s * cal["q90_adjustment"]),
        "magnitude": raw["magnitude"] * cal["magnitude_ratio"],
    }


def select(eligible, old_pred, fresh_pred, extreme):
    values = [np.asarray(x) for x in (eligible, old_pred, fresh_pred, extreme)]
    eligible, old_pred, fresh_pred, extreme = values
    require(
        eligible.ndim == 1
        and len(eligible) > 0
        and len(eligible) % 8 == 0
        and eligible.dtype == bool
        and all(
            x.shape == eligible.shape and x.dtype.kind in "fiu" and np.isfinite(x).all()
            for x in values[1:]
        )
        and (eligible.reshape(-1, 8).sum(1) <= 1).all()
        and not eligible.reshape(-1, 8)[:, [2, 4]].any()
        and ((extreme >= 0) & (extreme <= 1)).all(),
        "invalid original portfolio or score",
    )
    mean = 0.5 * old_pred + 0.5 * fresh_pred
    net = tr.after_cost(mean, tr.SLIP)
    return eligible & (net > 0) & (extreme < 0.25), mean, net
