"""Closed-window inputs and deliberately separate, delayed outcomes for the 4h study."""

import numpy as np


def _indices(bars, idx):
    idx = np.asarray(idx)
    if (
        bars.ndim != 2
        or bars.shape[1] != 8
        or idx.ndim != 1
        or not len(idx)
        or idx.dtype.kind not in "iu"
        or np.any(idx[1:] <= idx[:-1])
        or idx[0] < 0
        or idx[-1] >= len(bars)
    ):
        raise ValueError("invalid bars or nonchronological indices")
    return idx.astype(np.int64)


def patches(bars, tape, idx):
    """Return [time * asset, 24, 6]. No incomplete minute or forward input."""
    idx = _indices(bars, idx)
    if idx[0] < 1440 or tape.shape != (*bars.shape, 3):
        raise ValueError("need one day of complete history")
    ends = idx[:, None] + np.arange(-1380, 1, 60)
    u, inv = np.unique(ends.ravel(), return_inverse=True)
    positions = u[:, None] + np.arange(-60, 1)
    price = bars[positions].astype(np.float64, copy=False)
    flow = tape[positions[:, 1:]].astype(np.float64, copy=False)
    if (
        not np.isfinite(price).all()
        or np.any(price <= 0)
        or not np.isfinite(flow).all()
        or np.any(flow < 0)
        or np.any(flow[..., 1] > flow[..., 0])
    ):
        raise ValueError("invalid closed candles")
    gross = np.log(price[:, -1] / price[:, 0]) * 1e4
    vol = np.sqrt(np.square(np.log(price[:, 1:] / price[:, :-1]) * 1e4).sum(axis=1))
    market = np.broadcast_to(gross[:, [2, 4]].mean(axis=1, keepdims=True), gross.shape)
    quote, taker, _ = flow.sum(axis=1).transpose(2, 0, 1)
    imb = np.divide(2 * taker - quote, quote, out=np.zeros_like(quote), where=quote > 0)
    frame = np.stack([gross, vol, market, gross - market, np.log1p(quote), imb], axis=-1)
    out = (
        frame[inv.ravel()]
        .reshape(len(idx), 24, 8, 6)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 24, 6)
        .astype(np.float32)
    )
    if not np.isfinite(out).all():
        raise ValueError("nonfinite features")
    return out


def label(bars, idx):
    """Buy at the next close. Include the exit but not the entry in the dip test."""
    idx = _indices(bars, idx)
    if idx[-1] + 241 >= len(bars):
        raise ValueError("incomplete four-hour outcome")
    future = bars[idx[:, None] + np.arange(1, 242)].astype(np.float64, copy=False)
    if not np.isfinite(future).all() or np.any(future <= 0):
        raise ValueError("invalid outcome")
    entry = future[:, 0]
    return ((future[:, -1] / entry - 1) * 1e4).ravel(), (future[:, 1:].min(axis=1) <= entry * 0.995).ravel()


def grids(bars, tape):
    """Drop a whole time block on gaps. Future gaps exclude labels only."""
    valid = np.isfinite(bars).all(1) & np.isfinite(tape).all((1, 2))
    bad = np.r_[0, np.cumsum(~valid)]
    idx = np.arange(1499, len(bars), 60)
    idx = idx[bad[idx + 1] == bad[idx - 1440]]
    candidates = idx[((idx + 1) % 240 == 0) & (idx + 241 < len(bars))]
    return idx, candidates[bad[candidates + 242] == bad[candidates - 1440]]


def normalize(x, norm):
    mean, std = np.asarray(norm["mean"], dtype=np.float32), np.asarray(norm["std"], dtype=np.float32)
    if mean.shape != (6,) or std.shape != (6,) or not np.isfinite([mean, std]).all() or (std <= 0).any():
        raise ValueError("bad training statistics")
    return np.clip((x - mean) / std, -8, 8).astype(np.float32, copy=False)
