"""Spot-only 12h forecaster. Common return and within-basket spread share a fixed bp unit."""

import numpy as np

from scripts import spot_patch_model as patch
from scripts import spot_swing_data as data
from scripts import spot_swing_model as old
from scripts.spot_model_store import require

UNIT = 250.0
SLOTS = (0, 1, 3, 5, 6, 7)


def _six(t, x):
    return t.cat((x[:, :2], x[:, 3:4], x[:, 5:]), dim=1)


def network(torch, encoder=None):
    nn = torch.nn

    class Anchor(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence = patch.network(torch, encoder=encoder)
            self.sequence.head = nn.Identity()
            self.embed = nn.Sequential(
                nn.Linear(32 + data.WIDTH - 144, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(0.12),
                nn.Linear(96, 48),
                nn.SiLU(),
            )
            # Distinct market estimate, explicit BTC and ETH context, no asset identifiers.
            self.market = nn.Sequential(
                nn.Linear(144, 64), nn.SiLU(), nn.Dropout(0.10), nn.Linear(64, 4)
            )
            self.head = nn.Sequential(
                nn.Linear(144, 72), nn.SiLU(), nn.Dropout(0.10), nn.Linear(72, 6)
            )

        def forward(self, x):
            require(
                x.ndim == 2
                and x.shape[1] == data.WIDTH
                and len(x) > 0
                and len(x) % 8 == 0,
                "incomplete forecast group",
            )
            seq = self.sequence(x[:, :144].reshape(-1, 24, 6))
            z = self.embed(torch.cat((seq, x[:, 144:]), 1)).reshape(-1, 8, 48)
            common = _six(torch, z).mean(1)
            m = self.market(torch.cat((common, z[:, 2], z[:, 4]), 1))
            h = self.head(
                torch.cat(
                    (z, z - common[:, None, :], common[:, None, :].expand(-1, 8, -1)),
                    dim=2,
                )
            )
            # Enforce zero-mean signed spreads for the six investible slots (not BTC/ETH).
            relative = h[:, :, 0:1] - _six(torch, h[:, :, 0:1]).mean(1, keepdim=True)
            market = m[:, None, :].expand(-1, 8, -1)
            return torch.cat(
                (market[:, :, :1], relative, h[:, :, 1:], market[:, :, 1:]), 2
            ).reshape(-1, 10)

    return Anchor()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(a) for k, a in weights.items()}, strict=True
    )
    return net.eval()


def labels(y, adverse, s, drop, regime):
    # No forecast scale drift between the common return head and relative head.
    fields = old.labels(y, adverse, s, drop, regime)
    fields[:, 0] = y / UNIT
    return fields


def loss(torch, z, y):
    require(
        len(y) > 0 and len(y) % 8 == 0 and z.shape == y.shape == (len(y), 10),
        "invalid training shape",
    )
    f = torch.nn.functional
    h = _six(torch, z.reshape(-1, 8, 10))
    a = _six(torch, y.reshape(-1, 8, 10))
    actual = a[:, :, 0]
    market = actual.mean(1)
    alpha = actual - market[:, None]
    delta = h[:, :, 1]
    combined = h[:, :, 0] + delta
    spread = delta[:, :, None] - delta[:, None, :]
    realized = alpha[:, :, None] - alpha[:, None, :]
    conditional = f.binary_cross_entropy_with_logits(
        h[:, :, 5], a[:, :, 4], reduction="none"
    )
    # Robust signed regression plus a soft within-time rank target.
    return (
        f.smooth_l1_loss(h[:, 0, 0], market, beta=1.0)
        + f.smooth_l1_loss(delta, alpha, beta=0.75)
        + 0.7 * f.smooth_l1_loss(combined, actual, beta=1.0)
        + 0.45 * f.binary_cross_entropy_with_logits(spread, realized.sigmoid())
        + 0.4 * f.binary_cross_entropy_with_logits(h[:, :, 2], a[:, :, 1])
        + 0.5 * f.binary_cross_entropy_with_logits(h[:, :, 3], a[:, :, 2])
        + 0.6 * f.binary_cross_entropy_with_logits(h[:, :, 4], a[:, :, 3])
        + 0.65 * (conditional * a[:, :, 3]).sum() / a[:, :, 3].sum().clamp_min(1)
        + 0.35 * f.smooth_l1_loss(f.softplus(h[:, :, 6]), a[:, :, 7])
        + 0.55 * f.cross_entropy(h[:, 0, 7:10], a[:, 0, 9].long())
    )


def decode(outputs, s):
    z = np.asarray(outputs, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    require(
        s.ndim == 1
        and len(s) > 0
        and len(s) % 8 == 0
        and (s > 0).all()
        and np.isfinite(s).all()
        and z.ndim == 3
        and len(z) > 0
        and z.shape[1:] == (len(s), 10)
        and np.isfinite(z).all(),
        "bad anchor outputs",
    )
    blocks = z.reshape(len(z), -1, 8, 10)
    require(
        np.allclose(blocks[:, :, :, 0], blocks[:, :, :1, 0], rtol=0, atol=1e-6)
        and np.abs(blocks[:, :, SLOTS, 1].mean(-1)).max() < 2e-6
        and np.allclose(blocks[:, :, :, 7:], blocks[:, :, :1, 7:], rtol=0, atol=1e-6),
        "invalid common or relative forecast",
    )
    up, win, dip, conditional = (
        1 / (1 + np.exp(-np.clip(z[:, :, i], -60, 60))) for i in (2, 3, 4, 5)
    )
    ex = np.logaddexp(0, z[:, :, 6]) * s
    prob = np.exp(z[:, :, 7:] - z[:, :, 7:].max(-1, keepdims=True))
    state = (prob / prob.sum(-1, keepdims=True)).mean(0)
    gross = (z[:, :, 0] + z[:, :, 1]) * UNIT
    return {
        "pred": gross.mean(0),
        "common": z[:, :, 0].mean(0) * UNIT,
        "alpha": z[:, :, 1].mean(0) * UNIT,
        "sd": gross.std(0),
        "up": up.mean(0),
        "win": win.mean(0),
        "loss": dip.mean(0),
        "extreme": (dip * conditional).mean(0),
        "excess": ex.mean(0),
        "bear": state[:, 0],
        "neutral": state[:, 1],
        "bull": state[:, 2],
    }


def calibrate(raw, rows):
    # Estimate probability offsets on calibration only. Explicitly discard ALL price offsets.
    groups = old.calibrate(raw, rows)
    return [{**g, "residual": 0.0} for g in groups]


def adjust(raw, s, groups):
    require(all(g["residual"] == 0 for g in groups), "return uplift not permitted")
    result = old.adjust(raw, s, groups)
    require(np.array_equal(result["pred"], raw["pred"]), "return estimate shifted")
    return result


def assess(raw, rows):
    return old.assess(raw, rows)


def rank(v, raw):
    for key in ("loss", "excess", "extreme"):
        for a in (v["swing_" + key], raw[key]):
            require(
                a.shape == v["eligible"].shape
                and np.isfinite(a).all()
                and (a >= 0).all()
                and (key == "excess" or (a <= 1).all()),
                "invalid risk projection",
            )
    # No scorer can relax the prior model's risk veto or reduce its risk reserve.
    merged = {
        **raw,
        **{
            k: np.maximum(v["swing_" + k], raw[k])
            for k in ("loss", "excess", "extreme")
        },
    }
    return old.rank(v, merged)
