"""Twelve-hour within-basket ranker. Outputs have no order or price authority."""

import numpy as np

from scripts import spot_patch_model as patch
from scripts import spot_swing_data as data
from scripts.spot_model_store import require as check

TARGETS = (0, 1, 3, 5, 6, 7)
UNIT = 250.0


def labels(gross):
    y = np.asarray(gross, dtype=np.float64)
    check(
        y.ndim == 1 and len(y) > 0 and len(y) % 8 == 0 and np.isfinite(y).all(),
        "invalid target",
    )
    y = y.reshape(-1, 8)
    rel = (y - y[:, TARGETS].mean(1, keepdims=True)) / UNIT
    rel[:, [2, 4]] = 0
    return rel.astype(np.float32).reshape(-1, 1)


def six(t, x):
    return t.cat((x[:, :2], x[:, 3:4], x[:, 5:]), dim=1)


def network(torch, encoder=None):
    nn = torch.nn

    class Ranker(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence = patch.network(torch, encoder=encoder)
            self.sequence.head = nn.Identity()
            self.embed = nn.Sequential(
                nn.Linear(32 + data.WIDTH - 144, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(64, 32),
                nn.SiLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(128, 48), nn.SiLU(), nn.Dropout(0.1), nn.Linear(48, 1)
            )

        def forward(self, x):
            check(
                x.ndim == 2
                and x.shape[1] == data.WIDTH
                and len(x) > 0
                and len(x) % 8 == 0,
                "not a complete decision group",
            )
            seq = self.sequence(x[:, :144].reshape(-1, 24, 6))
            z = self.embed(torch.cat((seq, x[:, 144:]), 1)).reshape(-1, 8, 32)
            center = six(torch, z).mean(1, keepdim=True)
            side = torch.cat((z - center, z, z - z[:, 2:3], z - z[:, 4:5]), dim=2)
            score = self.head(side)
            return (score - six(torch, score).mean(1, keepdim=True)).reshape(-1, 1)

    return Ranker()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(a) for k, a in weights.items()}, strict=True
    )
    return net.eval()


def loss(torch, z, y):
    check(
        z.shape == y.shape == (len(z), 1) and len(z) > 0 and len(z) % 8 == 0,
        "partial rank batch",
    )
    f = torch.nn.functional
    pred, actual = (six(torch, p.reshape(-1, 8)) for p in (z, y))
    gaps = pred[:, :, None] - pred[:, None, :]
    realized = actual[:, :, None] - actual[:, None, :]
    # All 30 ordered, non-self comparisons per timestamp, without comparing different dates.
    target = 0.5 + 0.5 * realized.sign()
    cost = f.binary_cross_entropy_with_logits(gaps, target, reduction="none")
    pair = (cost.sum((1, 2)) - cost.diagonal(dim1=1, dim2=2).sum(1)) / 30
    return pair.mean() + 0.5 * f.smooth_l1_loss(pred, actual, beta=0.75)


def decode(outputs):
    scores = np.asarray(outputs, dtype=np.float64)
    check(
        scores.ndim == 3
        and scores.shape[0] > 0
        and scores.shape[2] == 1
        and scores.shape[1] > 0
        and scores.shape[1] % 8 == 0
        and np.isfinite(scores).all(),
        "invalid ensemble",
    )
    rank = scores.mean(axis=0).reshape(-1, 8)
    check(np.max(np.abs(rank[:, TARGETS].mean(1))) < 1e-5, "uncentered estimates")
    return rank.ravel()


def assess(rank, rows):
    pred = rank.reshape(-1, 8)[:, TARGETS]
    actual = labels(rows[2]).reshape(-1, 8)[:, TARGETS].astype(np.float64)
    check(pred.shape == actual.shape, "wrong assessment cohort")
    i, j = np.triu_indices(6, 1)
    logits = pred[:, i] - pred[:, j]
    sign = np.sign(actual[:, i] - actual[:, j])
    error = np.abs(pred - actual)
    huber = np.where(error < 0.75, 0.5 * error**2 / 0.75, error - 0.375)
    loss_pair = np.logaddexp(0, logits) - logits * (0.5 + 0.5 * sign)
    return {
        "score": float(loss_pair.mean() + 0.5 * huber.mean()),
        "mae_relative_bp": float(UNIT * error.mean()),
        "pair_accuracy": float(np.mean((np.sign(logits) * sign + 1) / 2)),
        "timestamps": len(pred),
    }
