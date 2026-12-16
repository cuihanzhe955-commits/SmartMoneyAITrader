"""Separate expected-payoff estimator. Spot research only; no connections."""

import numpy as np

from scripts import spot_netprofit_train as tr
from scripts import spot_patch_model as patch
from scripts.spot_model_store import require


def network(torch, encoder=None):
    nn = torch.nn

    class Payoff(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence = patch.network(torch, encoder=encoder)
            self.sequence.head = nn.Identity()
            self.head = nn.Sequential(
                nn.Linear(62, 64),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 7),
            )

        def forward(self, x):
            z = self.sequence(x[:, :144].reshape(-1, 24, 6))
            return self.head(torch.cat([z, x[:, 144:]], 1))

    return Payoff()


def load(torch, weights):
    net = network(torch)
    net.load_state_dict(
        {k: torch.as_tensor(v) for k, v in weights.items()}, strict=True
    )
    return net.eval()


def loss(torch, z, y):
    """Partial order of returns within the same timestamp, plus calibrated costs and paths."""
    require(
        z.shape == (len(y), 7) and y.shape == (len(z), 9) and len(y) % 8 == 0,
        "broken time block",
    )
    f = torch.nn.functional
    up = z[:, 0].sigmoid()
    gain, down = f.softplus(z[:, 1:3]).unbind(1)
    pred = up * gain - (1 - up) * down
    actual = y[:, 0]
    scale = y[:, 8]
    # Market-relative regression and pairwise ranking only within a simultaneous 8-symbol group.
    signed = ((pred - actual) * scale / 150).reshape(-1, 8)
    relative = signed - signed.mean(1, keepdim=True)
    scores = (pred * scale / 150).reshape(-1, 8)
    truth = (actual * scale / 150).reshape(-1, 8)
    differences = scores.unsqueeze(2) - scores.unsqueeze(1)
    target = truth.unsqueeze(2) - truth.unsqueeze(1)
    # Label smoothing makes nearly identical assets almost ties.
    rank = f.binary_cross_entropy_with_logits(differences, torch.sigmoid(target))
    cond = f.binary_cross_entropy_with_logits(z[:, 4], y[:, 4], reduction="none")
    magnitude = torch.where(y[:, 1] > 0, gain, down)
    return (
        f.binary_cross_entropy_with_logits(z[:, 0], y[:, 1]) * 0.6
        + 0.5 * f.binary_cross_entropy_with_logits(z[:, 6], y[:, 2])
        + 0.55 * f.binary_cross_entropy_with_logits(z[:, 3], y[:, 3])
        + 0.55 * (cond * y[:, 3]).sum() / y[:, 3].sum().clamp_min(1)
        + 0.3 * f.smooth_l1_loss(f.softplus(z[:, 5]), y[:, 7])
        + 0.35 * f.mse_loss(magnitude, actual.abs())
        + 0.45 * f.mse_loss(pred, actual)
        + 0.4 * f.smooth_l1_loss(relative, torch.zeros_like(relative))
        + 0.7 * rank
    )


def decode(outputs, s):
    s = np.asarray(s, dtype=np.float64)
    z = np.stack(outputs).astype(np.float64)
    require(
        s.ndim == 1
        and len(s)
        and z.shape == (len(outputs), len(s), 7)
        and np.isfinite(z).all()
        and np.isfinite(s).all()
        and (s > 0).all(),
        "bad logits or scale",
    )
    prob = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
    up, dip, conditional, win = (prob[:, :, i] for i in (0, 3, 4, 6))
    gain, down, excess = (np.logaddexp(0, z[:, :, i]) * s for i in (1, 2, 5))
    pred = up * gain - (1 - up) * down
    vals = {
        "up": up,
        "loss": dip,
        "extreme": dip * conditional,
        "win": win,
        "pred": pred,
        "excess": excess,
    }
    require(all(np.isfinite(v).all() for v in vals.values()), "nonfinite forecast")
    return {**{k: v.mean(0) for k, v in vals.items()}, "sd": pred.std(0)}


def select(
    eligible, pred, dip, excess, extreme, prior_extreme, prior_mixed, unfamiliar
):
    eligible = np.asarray(eligible)
    unfamiliar = np.asarray(unfamiliar)
    values = [
        np.asarray(u) for u in (pred, dip, excess, extreme, prior_extreme, prior_mixed)
    ]
    require(
        eligible.ndim == 1
        and eligible.size
        and eligible.size % 8 == 0
        and unfamiliar.shape == eligible.shape
        and eligible.dtype == unfamiliar.dtype == bool
        and not eligible.reshape(-1, 8)[:, [2, 4]].any()
        and all(
            u.shape == eligible.shape and u.dtype.kind in "fiu" and np.isfinite(u).all()
            for u in values
        ),
        "invalid payoff input",
    )
    pred, dip, excess, extreme, prior_extreme, prior_mixed = values
    require(
        (excess >= 0).all()
        and all(
            ((u >= 0) & (u <= 1)).all()
            for u in (dip, extreme, prior_extreme, prior_mixed)
        ),
        "bad loss probability or excess",
    )
    net = tr.after_cost(pred, tr.SLIP)
    margin = net - 12.5 * dip - 0.05 * excess
    safe = (
        eligible
        & ~unfamiliar
        & (extreme < 0.25)
        & (prior_extreme < 0.25)
        & (prior_mixed < 0.25)
    )
    score = np.where(safe, margin, -np.inf).reshape(-1, 8)
    ix = np.arange(len(score))
    chosen = score.argmax(1)
    flag = np.zeros_like(score, dtype=bool)
    flag[ix, chosen] = score[ix, chosen] > 0
    return flag.ravel(), net, margin
