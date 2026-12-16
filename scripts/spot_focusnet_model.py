"""Detached, decision-weighted calibration of the existing two-regime return model."""

from __future__ import annotations

import math

from scripts import spot_conditional_model as parent
from scripts.spot_model_store import require as check

network = parent.network
decode = parent.decode
metrics = parent.metrics
labels = parent.labels
WIDTH = parent.WIDTH
TARGETS = parent.TARGETS
UNIT = parent.UNIT
# Inherit the earlier cash comparison's softness and coefficient. No holdout search.
TEMPERATURE = parent.choice.TEMPERATURE
WEIGHT = parent.choice.WEIGHT


def selected_payoff(torch, output):
    """Implied net payoff in 250 bp units, for six investable rows only."""
    check(
        output.ndim == 2
        and output.shape[1] == 12
        and len(output) > 0
        and len(output) % 8 == 0,
        "expected complete panels",
    )
    z = output.reshape(-1, 8, 12)[:, TARGETS]
    p = z[..., 7].sigmoid()
    gain = torch.nn.functional.softplus(z[..., 8]) + z[..., 10]
    decline = -torch.nn.functional.softplus(z[..., 9]) + z[..., 11]
    return (p * gain + (1 - p) * decline).clamp(-1500 / UNIT, 1500 / UNIT)


def focus_weights(torch, net):
    """Cash carries the weight of all six coins at zero edge. Detach to prevent self-demotion."""
    check(
        net.ndim == 2 and net.shape[1] == 6 and len(net) > 0, "invalid six coin scores"
    )
    scores = net.detach() / TEMPERATURE
    cash = torch.full_like(scores[:, :1], math.log(len(TARGETS)))
    return torch.softmax(torch.cat([scores, cash], dim=1), dim=1)[:, :-1]


def focus_loss(torch, output, y):
    check(y.shape == (len(output), 6), "inconsistent outcomes")
    net = selected_payoff(torch, output)
    actual = y.reshape(-1, 8, 6)[:, TARGETS, 1]
    return (focus_weights(torch, net) * (net - actual).square()).sum(1).mean()


def loss(torch, output, y):
    # All original losses still apply, including on days when the best action was cash.
    return parent.loss(torch, output, y) + WEIGHT * focus_loss(torch, output, y)
