"""Small historical patch encoder. Reconstruct masked hours or predict a four-hour outcome."""

import numpy as np


def network(torch, *, pre=False, encoder=None):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(32)
            self.qkv = nn.Linear(32, 96)
            self.out = nn.Linear(32, 32)
            self.ff = nn.Sequential(
                nn.LayerNorm(32), nn.Linear(32, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 32)
            )
            self.drop = nn.Dropout(0.1)

        def forward(self, x):
            b, n, _ = x.shape
            q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
            attn = (q @ k.transpose(-1, -2) * (8**-0.5)).softmax(dim=-1)
            z = (attn @ v).transpose(1, 2).reshape(b, n, 32)
            x = x + self.drop(self.out(z))
            return x + self.drop(self.ff(x))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = nn.Parameter(torch.randn(1, 24, 32) * 0.02)
            self.input = nn.Linear(6, 32)
            self.encoder = nn.Sequential(Block(), Block(), nn.LayerNorm(32))
            self.head = nn.Linear(32, 6 if pre else 4)

        def forward(self, x):
            if pre:
                # A permutation in each example fixes the mask at exactly 6 hours.
                mask = torch.rand(x.shape[:2], device=x.device).argsort(1).argsort(1) < 6
                x = x.masked_fill(mask.unsqueeze(-1), 0.0)
            h = self.encoder(self.input(x) + self.pos)
            if pre:
                return self.head(h), mask
            return self.head((h.mean(1) + h[:, -1]) * 0.5)

    net = Model()
    if encoder is not None:
        if pre:
            raise ValueError("cannot warm-start pretraining")
        state = net.state_dict()
        keys = {k for k in state if not k.startswith("head.")}
        if set(encoder) != keys:
            raise ValueError("incomplete encoder or previous head")
        state.update({k: torch.as_tensor(encoder[k]) for k in keys})
        net.load_state_dict(state, strict=True)
    return net


def pre_loss(torch, raw, x):
    output, mask = raw
    err = torch.nn.functional.smooth_l1_loss(output, x, reduction="none").mean(-1)
    return (err * mask).sum() / mask.sum()


def loss(torch, out, y):
    f = torch.nn.functional
    return (
        f.smooth_l1_loss(out[:, 0], y[:, 0])
        + 0.2 * f.mse_loss(out[:, 0], y[:, 0])
        + f.binary_cross_entropy_with_logits(out[:, 1:], y[:, 1:])
    )


def weights(net):
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def load(torch, params):
    net = network(torch)
    net.load_state_dict({k: torch.as_tensor(v) for k, v in params.items()}, strict=True)
    return net.eval()


def predict(torch, net, x):
    with torch.inference_mode():
        return np.concatenate([net(torch.from_numpy(x[i : i + 512])).numpy() for i in range(0, len(x), 512)])


def decode(outputs):
    raw = np.stack(outputs).astype(np.float64)
    if raw.ndim != 3 or raw.shape[-1] != 4 or not np.isfinite(raw).all():
        raise ValueError("bad forecast")
    points = raw[:, :, 0].clip(-6, 6) * 150
    up, win, risk = (1 / (1 + np.exp(-raw[:, :, 1:].clip(-40, 40)))).mean(0).T
    return {"pred": points.mean(0), "sd": points.std(0), "up": up, "loss": risk, "win": win}
