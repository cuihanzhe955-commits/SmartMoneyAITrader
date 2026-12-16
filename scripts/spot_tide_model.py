"""Market sign and post-cost gain/loss magnitude on complete 8-series decision groups."""

import numpy as np

from scripts import spot_patch_model as patch
from scripts import spot_swing_data as data
from scripts.spot_model_store import require as check
from scripts.spot_peer_model import TARGETS, six

UNIT = 250.0
MAX_BP = 1500.0
FEE = 0.001
SLIP = 0.0015
STRESS = 0.003


def ratio(slip):
    return (1 - slip) * (1 - FEE) / ((1 + slip) * (1 + FEE))


def after_cost(gross, slip=SLIP):
    return (10000.0 + gross) * ratio(slip) - 10000.0


def before_cost(net):
    return (10000.0 + net) / ratio(SLIP) - 10000.0


def labels(gross):
    g = np.asarray(gross, dtype=np.float64)
    check(
        g.ndim == 1
        and g.size > 0
        and g.size % 8 == 0
        and np.isfinite(g).all()
        and (g > -10000).all(),
        "invalid gross returns",
    )
    market = g.reshape(-1, 8)[:, TARGETS].mean(1).repeat(8)
    net = after_cost(g)

    def cap(arr):
        return np.clip(arr, -MAX_BP, MAX_BP) / UNIT

    return np.column_stack(
        (net > 0, cap(net), after_cost(g, STRESS) > 0, g > 0, market > 0, cap(market))
    ).astype(np.float32)


def network(torch, encoder=None):
    nn = torch.nn

    class Direction(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence = patch.network(torch, encoder=encoder)
            self.sequence.head = nn.Identity()
            self.embed = nn.Sequential(
                nn.Linear(32 + data.WIDTH - 144, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(96, 48),
                nn.SiLU(),
            )
            self.market = nn.Sequential(
                nn.Linear(192, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 3)
            )
            self.asset = nn.Sequential(
                nn.Linear(288, 96), nn.SiLU(), nn.Dropout(0.1), nn.Linear(96, 5)
            )

        def forward(self, x):
            check(
                x.ndim == 2
                and x.shape[1] == data.WIDTH
                and len(x) > 0
                and len(x) % 8 == 0,
                "invalid decision group",
            )
            series = self.sequence(x[:, :144].reshape(-1, 24, 6))
            z = self.embed(torch.cat((series, x[:, 144:]), 1)).reshape(-1, 8, 48)
            members = six(torch, z)
            mean = members.mean(1, keepdim=True)
            spread = ((members - mean).square().mean(1, keepdim=True) + 1e-6).sqrt()
            common = torch.cat((mean, spread, z[:, 2:3], z[:, 4:5]), 2)
            market = self.market(common).expand(-1, 8, -1)
            side = self.asset(torch.cat((z, z - mean, common.expand(-1, 8, -1)), 2))
            return torch.cat((side, market), 2).reshape(-1, 8)

    return Direction()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(v) for k, v in weights.items()}, strict=True
    )
    return net.eval()


def loss(torch, z, y):
    check(
        len(z) > 0
        and len(z) % 8 == 0
        and z.shape == (len(z), 8)
        and y.shape == (len(z), 6),
        "incomplete group",
    )
    f = torch.nn.functional
    a = six(torch, z.reshape(-1, 8, 8))
    b = six(torch, y.reshape(-1, 8, 6))

    def conditional(raw, flag, value):
        pos, neg = f.softplus(raw[..., 1]), f.softplus(raw[..., 2])
        size = torch.where(flag > 0, pos, neg)
        expected = raw[..., 0].sigmoid() * (pos + neg) - neg
        return (
            f.binary_cross_entropy_with_logits(raw[..., 0], flag)
            + 0.15 * f.mse_loss(size, value.abs())
            + 0.10 * f.smooth_l1_loss(expected, value, beta=1.0)
        )

    # A market label contributes once per clock. BTC and ETH supply context only.
    return (
        conditional(a[..., :3], b[..., 0], b[..., 1])
        + conditional(a[:, 0, 5:], b[:, 0, 4], b[:, 0, 5])
        + 0.35 * f.binary_cross_entropy_with_logits(a[..., 3], b[..., 2])
        + 0.35 * f.binary_cross_entropy_with_logits(a[..., 4], b[..., 3])
    )


def decode(outputs):
    v = np.asarray(outputs, dtype=np.float64)
    check(
        v.ndim == 3
        and v.shape[0] > 0
        and v.shape[1] > 0
        and v.shape[1] % 8 == 0
        and v.shape[2] == 8
        and np.isfinite(v).all(),
        "invalid logits",
    )
    grouped = v.reshape(len(v), -1, 8, 8)
    check(
        np.allclose(grouped[:, :, :, 5:], grouped[:, :, :1, 5:], rtol=0, atol=1e-6),
        "market head mismatch",
    )

    def probability(i):
        return np.exp(-np.logaddexp(0.0, -v[:, :, i]))

    def component(i):
        win = probability(i)
        up = np.minimum(UNIT * np.logaddexp(0.0, v[:, :, i + 1]), MAX_BP)
        down = np.minimum(UNIT * np.logaddexp(0.0, v[:, :, i + 2]), MAX_BP)
        return win * up - (1 - win) * down

    # Combine each seed's conditional expectations, not independently averaged heads.
    own = before_cost(component(0))
    common = component(5)
    gross = 0.75 * own + 0.25 * common
    return {
        "pred": gross.mean(0),
        "market": common.mean(0),
        "market_up": probability(5).mean(0),
        "asset": own.mean(0),
        "sd": gross.std(0),
        "up": probability(4).mean(0),
        "win": probability(0).mean(0),
        "stress_win": probability(3).mean(0),
    }


def assess(raw, rows):
    g = np.asarray(rows[2], dtype=np.float64)
    target = labels(g).reshape(-1, 8, 6)[:, TARGETS]

    def six_values(k):
        a = raw[k]
        check(a.shape == g.shape and np.isfinite(a).all(), "invalid forecast rows")
        return a.reshape(-1, 8)[:, TARGETS]

    def brier(name, col):
        p = six_values(name)
        check(((p >= 0) & (p <= 1)).all(), "probability outside bounds")
        return float(np.mean((p - target[..., col]) ** 2))

    mae = float(np.abs(six_values("pred") - g.reshape(-1, 8)[:, TARGETS]).mean())
    check(
        np.allclose(
            raw["market_up"].reshape(-1, 8),
            raw["market_up"][::8, None],
            rtol=0,
            atol=1e-9,
        ),
        "market probabilities disagree",
    )
    market = brier("market_up", 4)
    net = brier("win", 0)
    stress = brier("stress_win", 2)
    sign = brier("up", 3)
    return {
        "score": market + net + 0.35 * (stress + sign) + 0.10 * mae / UNIT,
        "market_brier": market,
        "net_brier": net,
        "stress_brier": stress,
        "up_brier": sign,
        "mae_bp": mae,
        "timestamps": len(g) // 8,
        "market_direction": float(
            np.mean((six_values("market_up")[:, 0] > 0.5) == target[:, 0, 4])
        ),
    }
