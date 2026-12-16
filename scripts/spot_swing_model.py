"""Offline 12-hour market-conditional predictor and frozen nonoverlapping spot policy."""

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_patch_model as patch
from scripts import spot_payoff_model as previous
from scripts import spot_swing_data as data
from scripts import spot_tail_model as tail
from scripts.spot_model_store import require


def network(torch, encoder=None):
    nn = torch.nn

    class Swing(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence = patch.network(torch, encoder=encoder)
            self.sequence.head = nn.Identity()
            self.shared = nn.Sequential(
                nn.Linear(32 + data.WIDTH - 144, 80),
                nn.LayerNorm(80),
                nn.SiLU(),
                nn.Dropout(0.12),
                nn.Linear(80, 48),
                nn.SiLU(),
            )
            self.broad = nn.Sequential(nn.Linear(96, 40), nn.SiLU(), nn.Linear(40, 3))
            self.factors = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 7))
            self.locations = nn.Linear(96, 3)

        def forward(self, x):
            require(
                len(x) > 0 and len(x) % 8 == 0 and x.shape[1] == data.WIDTH,
                "incomplete eight-asset group",
            )
            seq = self.sequence(x[:, :144].reshape(-1, 24, 6))
            r = self.shared(torch.cat((seq, x[:, 144:]), dim=1)).reshape(-1, 8, 48)
            common = r.mean(1)
            major = (r[:, 2] + r[:, 4]) * 0.5
            logits = self.broad(torch.cat((common, major), 1))
            regime = logits[:, None, :].expand(-1, 8, -1).reshape(-1, 3)
            h = torch.cat((r, r - common[:, None, :]), 2).reshape(-1, 96)
            mu = (self.locations(h) * regime.softmax(1)).sum(1, keepdim=True)
            return torch.cat((self.factors(h), mu, regime), dim=1)

    return Swing()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(v) for k, v in weights.items()}, strict=True
    )
    return net.eval()


def labels(y, adverse, s, drop, market):
    require(
        y.shape == market.shape
        and len(y) % 8 == 0
        and np.isin(market, [0, 1, 2]).all()
        and (market.reshape(-1, 8) == market[::8, None]).all(),
        "bad regime label",
    )
    return np.column_stack([tail.labels(y, adverse, s, drop), s, market]).astype(
        np.float32
    )


def loss(torch, z, y):
    require(
        z.shape == (len(y), 11) and y.shape == (len(z), 10) and len(y) % 8 == 0,
        "bad swing label",
    )
    f = torch.nn.functional
    actual = y[:, 0]
    up = z[:, 0].sigmoid()
    gain, down = f.softplus(z[:, 1:3]).unbind(1)
    signed = (z[:, 7] + up * gain - (1 - up) * down) * 0.5
    relative = ((signed - actual) * y[:, 8] / 250).reshape(-1, 8)
    relerr = relative - relative.mean(1, keepdim=True)
    market = f.cross_entropy(z[::8, 8:11], y[::8, 9].long())
    # A second target learns signed return directly. Selection only sees probabilities.
    return (
        previous.loss(torch, z[:, :7], y[:, :9])
        + 0.85 * f.smooth_l1_loss(z[:, 7], actual, beta=1.5)
        + 0.55 * f.smooth_l1_loss(relerr, torch.zeros_like(relerr))
        + 0.55 * market
    )


def decode(outputs, s):
    z = np.asarray(outputs, dtype=np.float64)
    require(
        z.ndim == 3
        and z.shape[1:] == (len(s), 11)
        and len(s) % 8 == 0
        and np.isfinite(z).all(),
        "invalid swing logits",
    )
    raw = previous.decode(z[:, :, :7], s)
    regimes = z[:, :, 8:]
    probs = np.exp(regimes - regimes.max(axis=2, keepdims=True))
    state = (probs / probs.sum(axis=2, keepdims=True)).mean(0)
    signed = z[:, :, 7] * s
    pooled = 0.5 * (raw["pred"] + signed.mean(0))
    return {
        **raw,
        "pred": pooled,
        "direct": signed.mean(0),
        "conditional": raw["pred"],
        "bear": state[:, 0],
        "neutral": state[:, 1],
        "bull": state[:, 2],
    }


def scope(n):
    require(n > 0 and n % 8 == 0, "incomplete cross-section")
    return ~np.isin(np.arange(n) % 8, (2, 4))


def assess(raw, rows):
    _, s, y, adverse, _, _, market = rows
    use = scope(len(y))
    error = float(np.mean(np.abs((raw["pred"] - y)[use] / s[use])))
    extreme = float(
        np.square(raw["extreme"][use] - (adverse[use] >= 300 - 1e-9)).mean()
    )
    win = float(
        np.square(raw["win"][use] - (tr.after_cost(y[use], tr.SLIP) > 0)).mean()
    )
    state = np.column_stack([raw[k] for k in ("bear", "neutral", "bull")])[::8]
    brier = float(np.square(state - np.eye(3)[market[::8]]).sum(1).mean())
    return {
        "scaled_mae": error,
        "risk_brier": extreme,
        "win_brier": win,
        "market_brier": brier,
        "score": error + extreme + win + 0.25 * brier,
    }


def calibrate(raw, rows):
    _, s, y, adverse, drop, *_ = rows
    use = scope(len(s))
    # Same ex-ante volatility buckets as the four-hour parent.
    return tail.calibrate(
        {k: v[use] for k, v in raw.items()},
        y[use],
        adverse[use],
        drop[use],
        s[use] / np.sqrt(3.0),
    )


def adjust(raw, s, groups):
    return tail.adjust(raw, s / np.sqrt(3.0), groups)


def rank(v, raw):
    require(
        not {"truth", "drop", "timestamp", "observed_adverse", "environment"} & set(v),
        "premature labels",
    )
    base = v["eligible"]
    require(np.array_equal(base, scope(len(base))), "malformed context eligibility")
    for key in ["fresh_extreme", "tail_extreme", "role_mixed", "payoff_extreme"]:
        a = v[key]
        require(
            a.shape == base.shape
            and np.isfinite(a).all()
            and ((a >= 0) & (a <= 1)).all(),
            "invalid frozen risk",
        )
    return previous.select(
        base,
        raw["pred"],
        np.maximum(raw["loss"], v["tail_loss"]),
        np.maximum(raw["excess"], v["tail_excess"]),
        np.maximum.reduce((raw["extreme"], v["fresh_extreme"], v["payoff_extreme"])),
        v["tail_extreme"],
        v["role_mixed"],
        v["role_unfamiliar"],
    )


def schedule(stamps, mask):
    require(
        stamps.ndim == 1
        and stamps.dtype.kind == "i"
        and len(stamps) > 0
        and (stamps > 0).all()
        and (np.diff(stamps) >= 240 * 60000).all()
        and mask.dtype == bool
        and mask.shape == (len(stamps) * 8,)
        and not mask[~scope(len(mask))].any()
        and (mask.reshape(-1, 8).sum(1) <= 1).all(),
        "invalid swing request",
    )
    chosen = mask.reshape(-1, 8).copy()
    free_at = 0
    for j in np.flatnonzero(chosen.any(1)):
        if stamps[j] < free_at:
            chosen[j] = False
        else:
            free_at = int(stamps[j]) + data.HOLD * 60000
    return chosen
