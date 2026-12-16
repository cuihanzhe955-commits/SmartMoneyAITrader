"""Economic sign cost as an auxiliary loss. Offline only, no change to the order rule."""

from scripts import spot_focusnet_model as base
from scripts.spot_model_store import require as check

network = base.network
decode = base.decode
metrics = base.metrics
labels = base.labels
WIDTH = base.WIDTH
TARGETS = base.TARGETS
UNIT = base.UNIT
TEMPERATURE = base.TEMPERATURE
WEIGHT = base.WEIGHT


def coverage_loss(torch, output, y):
    """Dollar-weighted error on beating cash, averaged over all investable rows.

    Both payoff and label are *already net*, in the parent's 250 bp units.
    Weighting the logistic loss by realized magnitude penalizes a missed gain
    as well as taking a loss. No realized value is exposed to the decoder.
    """
    check(y.shape == (len(output), 6), "inconsistent outcomes")
    net = base.selected_payoff(torch, output)
    realized = y.reshape(-1, 8, 6)[:, TARGETS, 1].detach()
    margin = realized.sign() * net / TEMPERATURE
    return (realized.abs() * torch.nn.functional.softplus(-margin)).mean()


def loss(torch, output, y):
    return base.loss(torch, output, y) + WEIGHT * coverage_loss(torch, output, y)
