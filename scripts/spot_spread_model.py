"""Forecast the target's payoff, and support from the other five tradable assets."""

import numpy as np

from scripts import spot_tide_model as old
from scripts.spot_model_store import require as check

TARGETS = (0, 1, 3, 5, 6, 7)
WIDTH = 208
UNIT = 250.0


def labels(gross):
    g = np.asarray(gross, dtype=np.float64)
    check(
        g.ndim == 1
        and len(g) > 0
        and len(g) % 8 == 0
        and np.isfinite(g).all()
        and np.all(g > -10000),
        "invalid outcome group",
    )
    raw = g.reshape(-1, 8)
    targets = raw[:, TARGETS]
    # BCE and relative targets never include BTC or ETH as eligible peers.
    clipped = np.clip(targets, -1500, 1500)
    own = np.clip(raw, -1500, 1500)
    others = (clipped.sum(1, keepdims=True) - own) / 5
    count = (targets > 0).sum(1, keepdims=True) - (raw > 0)
    net = old.after_cost(raw)
    return (
        np.stack(
            [
                net > 0,
                np.clip(net, -1500, 1500) / UNIT,
                count >= 3,
                others / UNIT,
                (own - others) / UNIT,
                net < -300,
            ],
            -1,
        )
        .reshape(-1, 6)
        .astype(np.float32)
    )


def network(torch, initial=None):
    nn = torch.nn

    class Breadth(nn.Module):
        def __init__(self):
            super().__init__()
            self.hour = nn.Linear(6, 32)
            self.project = nn.Sequential(
                nn.Linear(192, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(240, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
                nn.Linear(48, 7),
            )

        def forward(self, x):
            check(
                x.ndim == 2 and x.shape[1] == WIDTH and len(x) > 0 and len(x) % 8 == 0,
                "incomplete feature grid",
            )
            h = torch.nn.functional.silu(self.hour(x[:, :144].reshape(-1, 24, 6)))
            pools = [h[:, -n:].mean(1) for n in (1, 4, 12, 24)]
            z = self.project(torch.cat([*pools, x[:, 144:]], 1)).reshape(-1, 8, 48)
            others = (z[:, TARGETS, :].sum(1, keepdim=True) - z) / 5
            context = torch.cat(
                [
                    z,
                    others,
                    z - others,
                    z[:, 2:3].expand(-1, 8, -1),
                    z[:, 4:5].expand(-1, 8, -1),
                ],
                -1,
            )
            return self.head(context).reshape(-1, 7)

    net = Breadth()
    if initial is not None:
        state = {
            k: torch.as_tensor(initial["sequence.input." + k])
            for k in ("weight", "bias")
        }
        net.hour.load_state_dict(state, strict=True)
    return net


def loss(torch, output, y):
    check(
        output.shape == (len(y), 7)
        and y.shape == (len(output), 6)
        and len(y) > 0
        and len(y) % 8 == 0,
        "unmatched target tensor",
    )
    z = output.reshape(-1, 8, 7)[:, TARGETS, :]
    target = y.reshape(-1, 8, 6)[:, TARGETS, :]
    f = torch.nn.functional
    pos, neg = f.softplus(z[..., 1]), f.softplus(z[..., 2])
    size = torch.where(target[..., 0] > 0, pos, neg)
    exp = z[..., 0].sigmoid() * (pos + neg) - neg
    gap = z[..., 5, None] - z[..., 5].unsqueeze(1)
    truth = target[..., 4, None] - target[..., 4].unsqueeze(1)
    # Each pair compares assets at one instant, never independent times.
    pair = f.binary_cross_entropy_with_logits(
        gap, 0.5 + 0.5 * truth.sign(), reduction="none"
    )
    pair = (pair.sum((1, 2)) - pair.diagonal(dim1=1, dim2=2).sum(1)).mean() / 30
    return (
        f.binary_cross_entropy_with_logits(z[..., 0], target[..., 0])
        + 0.35 * f.mse_loss(size, target[..., 1].abs())
        + 0.25 * f.smooth_l1_loss(exp, target[..., 1])
        + f.binary_cross_entropy_with_logits(z[..., 3], target[..., 2])
        + 0.3 * f.smooth_l1_loss(z[..., 4], target[..., 3])
        + 0.3 * f.smooth_l1_loss(z[..., 5], target[..., 4])
        + 0.4 * f.binary_cross_entropy_with_logits(z[..., 6], target[..., 5])
        + 0.5 * pair
    )


def gross_from_net(net_bp):
    # Promote before the 10,000 bp offset. In float32 this operation can
    # erase sub-basis-point precision even for small, unclipped returns.
    return old.before_cost(np.asarray(net_bp, dtype=np.float64))


def decode(logits):
    z = np.asarray(logits, dtype=np.float64)
    check(
        z.ndim == 3
        and len(z) > 0
        and z.shape[1] > 0
        and z.shape[1] % 8 == 0
        and z.shape[2] == 7
        and np.isfinite(z).all(),
        "invalid expert logits",
    )

    def probability(i):
        return np.exp(-np.logaddexp(0.0, -z[..., i]))

    win = probability(0)
    pos, neg = [np.minimum(1500.0, UNIT * np.logaddexp(0.0, z[..., k])) for k in (1, 2)]
    expected = (win * pos - (1.0 - win) * neg).mean(0)
    return {
        "pred": gross_from_net(expected),
        "win": win.mean(0),
        "breadth": probability(3).mean(0),
        "support": np.clip(z[..., 4] * UNIT, -1500, 1500).mean(0),
        "relative": np.clip(z[..., 5] * UNIT, -3000, 3000).mean(0),
        "tail": probability(6).mean(0),
    }


def metrics(pred, gross):
    target = labels(gross).reshape(-1, 8, 6)[:, TARGETS]

    def extract(k):
        return pred[k].reshape(-1, 8)[:, TARGETS]

    true = gross.reshape(-1, 8)[:, TARGETS]
    error = np.abs(extract("pred") - true)
    brier = float(np.square(extract("breadth") - target[..., 2]).mean())
    cost = float(np.square(extract("win") - target[..., 0]).mean())
    tail = float(np.square(extract("tail") - target[..., 5]).mean())
    rel = float(np.abs(extract("relative") / UNIT - target[..., 4]).mean())
    support = float(np.abs(extract("support") / UNIT - target[..., 3]).mean())
    return {
        "score": float(error.mean() / UNIT + rel + support + brier + cost + tail),
        "mae_bp": float(error.mean()),
        "relative_mae_bp": rel * UNIT,
        "support_mae_bp": support * UNIT,
        "breadth_brier": brier,
        "net_win_brier": cost,
        "tail_brier": tail,
    }
