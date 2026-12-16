"""Four-hour research only. Predict the severity, not just the sign, of adverse paths."""

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_patch_features as pf
from scripts import spot_patch_model as patch
from scripts.spot_model_store import require

WIDTH = 10
EXTREME = 300.0
EXCESS = 200.0


def adverse(bars, idx):
    idx = pf._indices(bars, idx)
    require(idx[-1] + 241 < len(bars), "incomplete adverse horizon")
    path = bars[idx[:, None] + np.arange(1, 242)].astype(np.float64, copy=False)
    require(np.isfinite(path).all() and (path > 0).all(), "invalid adverse prices")
    return (1e4 * (1 - path.min(axis=1) / path[:, 0])).ravel()


def scale(x):
    """Four-hour risk scale from the preceding 24 closed hours, including near-term volatility."""
    x = np.asarray(x, dtype=np.float64)
    require(
        x.ndim == 3 and x.shape[1:] == (24, 6) and np.isfinite(x).all(),
        "invalid hourly data",
    )
    vol = x[:, :, 1]
    require((vol >= 0).all(), "negative volatility")
    return np.sqrt(2 * (np.square(vol).mean(1) + np.square(vol[:, -4:]).mean(1))).clip(
        40, 600
    )


def inputs(x, norm):
    """Keep the old 24-hour encoder and add uncompressed short-window market divergence."""
    # A single prefix from patches() can retain time/asset transposed strides.
    # Force identical reduction order in batch training and one-window inference.
    x = np.ascontiguousarray(x)
    s = scale(x)
    require(len(x) > 0 and len(x) % 8 == 0, "need complete cross section")
    ret = x[:, -4:, 0].astype(np.float64).sum(1)
    market = ret.reshape(-1, 8)[:, [2, 4]]
    context = np.repeat(market, 8, axis=0)
    breadth = np.repeat((ret.reshape(-1, 8) < 0).mean(1), 8)
    features = (
        np.column_stack(
            [
                np.log(s / 150),
                ret / s,
                x[:, -1, 0] / s,
                (ret - context.mean(1)) / s,
                context[:, 0] / 150,
                context[:, 1] / 150,
                breadth,
                x[:, -4:, 5].mean(1) * 5,
                np.log((1 + x[:, -4:, 1].mean(1)) / (1 + x[:, :, 1].mean(1))),
                x[:, -4:, 4].mean(1) - x[:, :, 4].mean(1),
            ]
        )
        .clip(-12, 12)
        .astype(np.float32)
    )
    require(np.isfinite(features).all(), "nonfinite context")
    extra = np.broadcast_to(features[:, None], (len(x), 24, WIDTH))
    return np.concatenate((pf.normalize(x, norm), extra), axis=2), s


def network(torch, encoder=None):
    nn = torch.nn

    class Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = patch.network(torch, encoder=encoder)
            self.encoder.head = nn.Identity()
            self.head = nn.Sequential(
                nn.Linear(32 + WIDTH, 48), nn.SiLU(), nn.Linear(48, 10)
            )

        def forward(self, x):
            return self.head(torch.cat((self.encoder(x[:, :, :6]), x[:, 0, 6:]), dim=1))

    return Tail()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(v) for k, v in weights.items()}, strict=True
    )
    return net.eval()


def labels(gross, draw, scale_bp, drop):
    require(
        gross.shape == draw.shape == scale_bp.shape == drop.shape, "misaligned labels"
    )
    require(
        np.isfinite([gross, draw, scale_bp]).all()
        and (scale_bp > 0).all()
        and (draw >= 0).all(),
        "bad labels",
    )
    return np.column_stack(
        [
            gross / scale_bp,
            gross > 0,
            tr.after_cost(gross, tr.SLIP) > 0,
            drop,
            draw >= EXTREME - 1e-9,
            gross <= -EXTREME + 1e-9,
            draw / scale_bp,
            np.maximum(draw - EXCESS, 0) / scale_bp,
        ]
    ).astype(np.float32)


def loss(torch, out, y):
    if out.shape != (len(y), 10) or y.shape != (len(out), 8) or len(out) % 8:
        raise ValueError("expected full chronological cross sections")
    f = torch.nn.functional
    up = out[:, 0].sigmoid()
    gain, fall, path, excess, q90 = f.softplus(out[:, 5:]).unbind(1)
    payoff = up * gain - (1 - up) * fall
    observed = torch.where(y[:, 1] > 0, gain, fall)
    # P(draw>=300) = P(draw>=50) * P(draw>=300|draw>=50).
    # Proper conditional loss, without upweighting rare events into false probabilities.
    conditional = f.binary_cross_entropy_with_logits(
        out[:, 3], y[:, 4], reduction="none"
    )
    cond = (conditional * y[:, 3]).sum() / y[:, 3].sum().clamp_min(1)
    err = y[:, 6] - q90
    residual = (payoff - y[:, 0]).reshape(-1, 8)
    return (
        f.binary_cross_entropy_with_logits(out[:, :3], y[:, 1:4])
        + 0.5 * cond
        + 0.5 * f.binary_cross_entropy_with_logits(out[:, 4], y[:, 5])
        + 0.5 * f.mse_loss(observed, y[:, 0].abs())
        + 0.5 * residual.square().mean()
        + 0.2 * (residual - residual.mean(1, keepdim=True)).square().mean()
        + 0.35 * f.mse_loss(path, y[:, 6])
        + 0.35 * f.mse_loss(excess, y[:, 7])
        + 0.5 * torch.maximum(0.9 * err, -0.1 * err).mean()
    )


def decode(outputs, s):
    z = np.stack(outputs).astype(np.float64)
    require(
        z.ndim == 3 and z.shape[1:] == (len(s), 10) and np.isfinite(z).all(),
        "invalid logits",
    )
    require(
        s.shape == (z.shape[1],) and np.isfinite(s).all() and (s > 0).all(),
        "bad volatility",
    )
    up, win, dip, conditional, crash = np.moveaxis(
        1 / (1 + np.exp(-z[:, :, :5].clip(-60, 60))), 2, 0
    )
    gain, fall, path, excess, q90 = np.moveaxis(np.logaddexp(0, z[:, :, 5:]), 2, 0) * s
    point = up * gain - (1 - up) * fall
    raw = {
        "pred": point,
        "up": up,
        "win": win,
        "loss": dip,
        "extreme": dip * conditional,
        "crash": crash,
        "downside": fall,
        "adverse": path,
        "excess": excess,
        "q90": q90,
    }
    return {**{k: v.mean(axis=0) for k, v in raw.items()}, "sd": point.std(0)}


def metrics(raw, y, draw, drop, s):
    # Epoch choice uses only the selection split. No PnL optimization on calibration or test.
    ext = draw >= EXTREME - 1e-9
    negative = y < 0
    require(
        negative.any() and ext.any() and (~ext).any(), "insufficient tail validation"
    )
    error = draw - raw["q90"]
    pin = np.maximum(0.9 * error, -0.1 * error)
    stats = {
        "gross_mae": float(np.abs(raw["pred"] - y).mean()),
        "adverse_mae": float(np.abs(raw["adverse"] - draw).mean()),
        "downside_mae": float(np.abs(raw["downside"][negative] + y[negative]).mean()),
        "tail_brier": float(np.mean((raw["extreme"] - ext) ** 2)),
        "drop_brier": float(np.mean((raw["loss"] - drop) ** 2)),
        "close_tail_brier": float(
            np.mean((raw["crash"] - (y <= -EXTREME + 1e-9)) ** 2)
        ),
        "q90_pinball_bp": float(pin.mean()),
        "q90_coverage": float((error <= 0).mean()),
        "n": len(y),
        "events": int(ext.sum()),
    }
    stats["score"] = float(
        np.mean(
            (np.abs(raw["pred"] - y) + 0.5 * np.abs(raw["adverse"] - draw) + pin) / s
        )
        + stats["drop_brier"]
        + 2 * stats["tail_brier"]
        + stats["close_tail_brier"]
    )
    return stats


def band(s):
    return np.digitize(s, [100, 200])


def calibrate(raw, y, draw, drop, s):
    """Separate bias corrections in volatility units. Preserve within-band differences."""
    require(
        len(s) >= 3
        and np.isfinite(
            [raw["pred"], raw["loss"], raw["extreme"], y, draw, drop, s]
        ).all()
        and (s > 0).all(),
        "invalid calibration",
    )
    groups = []
    # Zero-centered prior of 256 examples, fixed before scoring.
    for i in range(3):
        mask = band(s) == i
        n = int(mask.sum())
        require(n > 0, "empty volatility calibration bucket")
        groups.append(
            {
                "n": n,
                "residual": float(
                    np.clip(
                        ((y - raw["pred"])[mask] / s[mask]).sum() / (n + 256),
                        -0.25,
                        0.25,
                    )
                ),
                "drop": float((drop[mask] - raw["loss"][mask]).sum() / (n + 256)),
                "tail": float(
                    ((draw[mask] >= EXTREME - 1e-9) - raw["extreme"][mask]).sum()
                    / (n + 256)
                ),
            }
        )
    return groups


def adjust(raw, s, groups):
    require(
        len(groups) == 3 and all(row["n"] > 0 for row in groups),
        "bad calibration groups",
    )
    params = np.array([[g[k] for k in ("residual", "drop", "tail")] for g in groups])
    require(
        np.isfinite(params).all() and (np.abs(params) <= [0.25, 1, 1]).all(),
        "bad correction",
    )
    residual, drop, tail = params[band(s)].T
    risk = (raw["loss"] + drop).clip(0, 1)
    return {
        **raw,
        "pred": raw["pred"] + residual * s,
        "loss": risk,
        "extreme": np.minimum((raw["extreme"] + tail).clip(0, 1), risk),
    }


def select(pred, risk, extreme, excess, eligible):
    arrays = [np.asarray(a) for a in (pred, risk, extreme, excess, eligible)]
    pred, risk, extreme, excess, eligible = arrays
    require(
        pred.ndim == 1
        and pred.size > 0
        and pred.size % 8 == 0
        and all(x.shape == pred.shape for x in arrays)
        and eligible.dtype == bool
        and not eligible.reshape(-1, 8)[:, [2, 4]].any()
        and np.isfinite(arrays[:4]).all()
        and ((extreme >= 0) & (extreme <= risk) & (risk <= 1)).all()
        and (excess >= 0).all(),
        "invalid opportunity or context",
    )
    margin = tr.after_cost(pred, tr.SLIP) - 12.5 * risk - 0.05 * excess
    candidate = np.where(eligible & (extreme < 0.25), margin, -np.inf).reshape(-1, 8)
    top = candidate.argmax(axis=1)
    row = np.arange(len(top))
    result = np.zeros_like(candidate, dtype=bool)
    result[row, top] = candidate[row, top] > 0
    return result.ravel()


def attach(v, name, raw):
    for k, value in raw.items():
        v[name + "_" + k] = value
    v[name + "_net"] = tr.after_cost(raw["pred"], tr.SLIP)
    v[name + "_flag"] = select(
        raw["pred"], raw["loss"], raw["extreme"], raw["excess"], v["eligible"]
    )
