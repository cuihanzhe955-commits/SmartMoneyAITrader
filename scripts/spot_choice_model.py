"""A cost-aware auxiliary portfolio objective. Training weights are never order sizes."""

import math

from scripts import spot_spread_model as base

WEIGHT = 0.35
DOWNSIDE = 0.20
TEMPERATURE = 0.5
WIDTH = base.WIDTH
network = base.network
labels = base.labels
decode = base.decode
metrics = base.metrics


def cash_loss(torch, output, y):
    """Simultaneously compare the six instruments with uninvested cash (zero net)."""
    if (
        output.ndim != 2
        or output.shape != (len(y), 7)
        or not len(y)
        or len(y) % 8
        or y.shape != (len(output), 6)
    ):
        raise ValueError("incomplete group")
    z = output.reshape(-1, 8, 7)[:, base.TARGETS]
    # Target column 1 is already net of round-trip fee and slippage, in 250 bp units.
    observed = y.reshape(-1, 8, 6)[:, base.TARGETS, 1]
    win = z[..., 0].sigmoid()
    payoff = torch.nn.functional.softplus(z[..., 1:3]).clamp(max=1500.0 / base.UNIT)
    score = win * payoff[..., 0] - (1 - win) * payoff[..., 1]
    # At zero edge, all coin weights combined equal the weight of cash.
    scores = torch.cat(
        (
            score / TEMPERATURE,
            torch.full_like(score[:, :1], math.log(len(base.TARGETS))),
        ),
        1,
    )
    weights = torch.softmax(scores, 1)[:, :-1]
    utility = observed - DOWNSIDE * torch.relu(-observed)
    return -(weights * utility).sum(1).mean()


def loss(torch, output, y):
    # Preserve the original supervised, pairwise and extreme-risk losses.
    return base.loss(torch, output, y) + WEIGHT * cash_loss(torch, output, y)
