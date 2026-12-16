"""12-hour net returns: sign, conditional market magnitude and two centered local outcomes."""

import numpy as np

from scripts import spot_choice_model as choice
from scripts import spot_factor_model as previous
from scripts import spot_spread_model as base
from scripts.spot_model_store import require as check

WIDTH = base.WIDTH
TARGETS = base.TARGETS
UNIT = base.UNIT
labels = base.labels
metrics = base.metrics


def network(torch, initial=None):
    nn = torch.nn

    class Conditional(nn.Module):
        def __init__(self):
            super().__init__()
            # Same feature encoder and supervised heads as the cash experiment.
            original = choice.network(torch, initial)
            self.hour, self.project, self.head = (
                original.hour,
                original.project,
                original.head,
            )
            self.market = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.Linear(48, 3))
            self.relative = nn.Sequential(
                nn.Linear(240, 48), nn.SiLU(), nn.Linear(48, 2)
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
            return torch.cat((self.head(local), market, residual), -1).reshape(-1, 12)

    return Conditional()


def loss(torch, output, y):
    """The observed regime only routes the loss. Inference sees neither label nor regime."""
    check(output.ndim == 2 and output.shape == (len(y), 12), "conditional output shape")
    shared, deviations = previous.components(torch, y)
    z = output.reshape(-1, 8, 12)[:, TARGETS]
    f = torch.nn.functional
    up = shared > 0
    market = z[:, 0, 7:10]
    magnitude = f.softplus(torch.where(up, market[:, 1:2], market[:, 2:3]))
    local = torch.where(up, z[:, :, 10], z[:, :, 11])
    return (
        choice.loss(torch, output[:, :7], y)
        + f.binary_cross_entropy_with_logits(market[:, :1], up.to(output.dtype))
        + f.mse_loss(magnitude, shared.abs())
        + f.mse_loss(local, deviations)
    )


def decode(logits):
    z = np.asarray(logits, dtype=np.float64)
    check(
        z.ndim == 3
        and z.shape[0] > 0
        and z.shape[1] > 0
        and z.shape[1] % 8 == 0
        and z.shape[2] == 12
        and np.isfinite(z).all(),
        "invalid conditional forecasts",
    )
    # Decode each member first. Averaging probabilities and magnitudes separately
    # would silently mix different members' market and coin predictions.
    out = choice.decode(z[:, :, :7])
    up = np.exp(-np.logaddexp(0.0, -z[..., 7]))
    gain = np.logaddexp(0.0, z[..., 8]) + z[..., 10]
    loss_case = -np.logaddexp(0.0, z[..., 9]) + z[..., 11]
    net = np.clip((up * gain + (1.0 - up) * loss_case) * UNIT, -1500.0, 1500.0)
    out["pred"] = base.gross_from_net(net.mean(axis=0))
    out["market_up"] = up.mean(axis=0)
    return out
