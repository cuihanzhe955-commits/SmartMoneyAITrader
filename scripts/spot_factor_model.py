"""Decompose each 12h net return into market and cross-sectional components."""

import numpy as np

from scripts import spot_choice_model as choice
from scripts import spot_spread_model as base
from scripts.spot_model_store import require as check

WIDTH = base.WIDTH
TARGETS = base.TARGETS
UNIT = base.UNIT
labels = base.labels
metrics = base.metrics


def network(torch, initial=None):
    nn = torch.nn

    class Factors(nn.Module):
        def __init__(self):
            super().__init__()
            # Same feature encoder and supervised heads as the cash experiment.
            original = choice.network(torch, initial)
            self.hour, self.project, self.head = (
                original.hour,
                original.project,
                original.head,
            )
            self.market = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.Linear(48, 1))
            self.relative = nn.Sequential(
                nn.Linear(240, 48), nn.SiLU(), nn.Linear(48, 1)
            )

        def forward(self, x):
            check(
                x.ndim == 2 and x.shape[1] == WIDTH and len(x) > 0 and len(x) % 8 == 0,
                "incomplete factor grid",
            )
            h = torch.nn.functional.silu(self.hour(x[:, :144].reshape(-1, 24, 6)))
            pools = [h[:, -n:].mean(1) for n in (1, 4, 12, 24)]
            z = self.project(torch.cat([*pools, x[:, 144:]], 1)).reshape(-1, 8, 48)
            panel = z[:, TARGETS].mean(1, keepdim=True)
            peers = (6 * panel - z) / 5
            context = torch.cat((panel, z[:, 2:3], z[:, 4:5]), -1)
            local = torch.cat(
                (
                    z,
                    peers,
                    z - peers,
                    z[:, 2:3].expand(-1, 8, -1),
                    z[:, 4:5].expand(-1, 8, -1),
                ),
                -1,
            )
            market = self.market(context).expand(-1, 8, -1)
            residual = self.relative(local)
            residual = residual - residual[:, TARGETS].mean(1, keepdim=True)
            return torch.cat((self.head(local), market, residual), -1).reshape(-1, 9)

    return Factors()


def components(torch, y):
    check(
        y.ndim == 2 and y.shape[1] == 6 and 0 < len(y) and not len(y) % 8,
        "incomplete outcome grid",
    )
    # The economic target is already net of both fees and slip, in 250-bp units.
    net = y.reshape(-1, 8, 6)[:, TARGETS, 1]
    common = net.mean(1, keepdim=True)
    return common, net - common


def loss(torch, output, y):
    check(output.ndim == 2 and output.shape == (len(y), 9), "factor output shape")
    shared, deviations = components(torch, y)
    z = output.reshape(-1, 8, 9)[:, TARGETS]
    market = z[:, :1, 7]
    local = z[:, :, 8]
    supervised = choice.loss(torch, output[:, :7], y)
    f = torch.nn.functional
    # Mean squared errors target conditional averages, not winning odds.
    return supervised + f.mse_loss(market, shared) + f.mse_loss(local, deviations)


def decode(logits):
    z = np.asarray(logits, dtype=np.float64)
    check(
        z.ndim == 3
        and z.shape[0] > 0
        and z.shape[1] > 0
        and not z.shape[1] % 8
        and z.shape[2] == 9
        and np.isfinite(z).all(),
        "invalid factor forecasts",
    )
    decoded = choice.decode(z[:, :, :7])
    net = np.clip((z[..., 7] + z[..., 8]) * UNIT, -1500.0, 1500.0).mean(0)
    # The frozen risk engine expects gross bp. Convert once, never debit costs twice.
    decoded["pred"] = base.gross_from_net(net)
    return decoded
