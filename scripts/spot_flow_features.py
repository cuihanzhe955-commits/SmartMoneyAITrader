"""Past-only spot trade-flow and funding features for offline historical study."""

import numpy as np

_FLOW_WINDOWS = (15, 60, 240)
_MINUTE_BASELINE = 1440
_HIGH_WINDOW = 480
_HOUR_MS = 3_600_000
_ASSETS = 8
_MAX_CHUNK = 128

NAMES = tuple(
    f"{name}_{window}m"
    for window in _FLOW_WINDOWS
    for name in ("imbalance", "relative_volume", "relative_trade_intensity")
) + (
    "drawdown_480m",
    "move_60m_vs_480m",
    "move_240m_vs_480m",
    "reversal_with_selling",
    "btc_funding",
    "eth_funding",
)


def past_funding(stamps, rates):
    """Return BTC and ETH funding as known at least one hour before decisions.

    Funding rows contain a UTC millisecond timestamp and decimal funding rate.
    A row must be between one and ten hours old, inclusive, at the decision.
    """
    stamps = np.asarray(stamps, dtype=np.float64)
    if stamps.ndim != 1 or not np.all(np.isfinite(stamps)):
        raise ValueError("stamps must be a finite vector of UTC milliseconds")
    if len(rates) != 2:
        raise ValueError("rates must contain BTC and ETH histories")

    known = np.empty((stamps.size, 2), dtype=np.float64)
    for asset, history in enumerate(rates):
        history = np.asarray(history, dtype=np.float64)
        if history.ndim != 2 or history.shape[1] != 2 or not len(history):
            raise ValueError("funding history must have shape [events, 2]")
        times = history[:, 0]
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError(
                "funding event times must be finite and strictly increasing"
            )
        event = np.searchsorted(times, stamps - _HOUR_MS, side="right") - 1
        if np.any(event < 0):
            raise ValueError("missing funding event at the one-hour cutoff")
        age = stamps - times[event]
        if np.any(age > 10 * _HOUR_MS):
            raise ValueError("funding event is more than ten hours old")
        known[:, asset] = history[event, 1]
    if not np.all(np.isfinite(known)):
        raise ValueError("selected funding event has a nonfinite rate")
    return known


def _ratio(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0
    )


def _imbalance(flow):
    quote, taker = flow[..., 0], flow[..., 1]
    return _ratio(2 * taker - quote, quote)


def features(bars, tape, t, stamps, rates):
    """Return finite float32 [decisions, assets, features] in NAMES order.

    ``t`` indexes the last closed one-minute bar at each decision. ``stamps``
    contains those decisions' close edges in UTC milliseconds. Flow columns are
    quote turnover, taker-buy quote turnover, and trade count. Short-window
    flow averages include the last closed bar and are divided by the 1,440
    preceding bars' average, minus one. An empty reference gives zero. Signed
    imbalance is buy minus sell turnover, divided by total quote turnover.

    Short log returns are centered by their time-scaled 480-minute log return.
    The reversal feature weights the latest 15-minute return by net selling over
    the preceding disjoint 60 minutes. Drawdown uses a 480-close trailing high.
    BTC and ETH funding are market context repeated across all eight assets.
    """
    bars = np.asarray(bars, dtype=np.float64)
    tape = np.asarray(tape, dtype=np.float64)
    t = np.asarray(t)
    if bars.ndim != 2 or bars.shape[1] != _ASSETS:
        raise ValueError("bars must have shape [minutes, 8]")
    if tape.shape != (*bars.shape, 3):
        raise ValueError("tape must have shape [minutes, 8, 3]")
    if t.ndim != 1 or t.dtype.kind not in "iu":
        raise ValueError("t must be a vector of integer decision rows")
    if np.any(t < _MINUTE_BASELINE) or np.any(t >= len(bars)):
        raise ValueError("every decision must have 1,440 preceding minutes")
    t = t.astype(np.intp, copy=False)
    if np.shape(stamps) != t.shape:
        raise ValueError("stamps must have one item per decision row")
    funding = past_funding(stamps, rates)
    result = np.empty((len(t), _ASSETS, len(NAMES)), dtype=np.float32)
    if not len(t):
        return result

    usable_tape = np.all(np.isfinite(tape) & (tape >= 0), axis=(1, 2))
    usable_tape &= np.all(tape[..., 1] <= tape[..., 0], axis=1)
    usable_bars = np.all(np.isfinite(bars) & (bars > 0), axis=1)
    invalid_count = np.r_[0, np.cumsum(~(usable_tape & usable_bars))]
    if np.any(invalid_count[t + 1] != invalid_count[t - _MINUTE_BASELINE]):
        raise ValueError("invalid bars or tape in a requested decision window")

    prefix = np.empty((len(tape) + 1, _ASSETS, 3), dtype=np.float64)
    prefix[0] = 0
    np.cumsum(np.where(usable_tape[:, None, None], tape, 0), axis=0, out=prefix[1:])
    reference = (prefix[t] - prefix[t - _MINUTE_BASELINE]) / _MINUTE_BASELINE
    end = t + 1
    for k, window in enumerate(_FLOW_WINDOWS):
        recent = prefix[end] - prefix[end - window]
        result[..., 3 * k] = _imbalance(recent)
        active_reference = reference[..., ::2] != 0
        ratio = _ratio(recent[..., ::2] / window, reference[..., ::2])
        result[..., 3 * k + 1 : 3 * k + 3] = ratio - active_reference

    for start in range(0, len(t), _MAX_CHUNK):
        stop = start + _MAX_CHUNK
        rows = t[start:stop, None] - np.arange(_HIGH_WINDOW)
        high = np.max(bars[rows], axis=1)
        result[start:stop, :, 9] = bars[t[start:stop]] / high - 1

    close = np.log(bars[t])
    long_move = close - np.log(bars[t - _HIGH_WINDOW])
    for column, window in enumerate((60, 240), start=10):
        result[..., column] = (
            close - np.log(bars[t - window]) - (window / _HIGH_WINDOW) * long_move
        )

    previous = prefix[end - 15] - prefix[end - 75]
    selling = np.maximum(0, -_imbalance(previous))
    result[..., 12] = selling * (close - np.log(bars[t - 15]))
    result[..., 13:15] = funding[:, None, :]
    if not np.all(np.isfinite(result)):
        raise ValueError("feature values exceed finite float32 range")
    return result
