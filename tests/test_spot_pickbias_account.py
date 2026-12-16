import numpy as np
import pytest

from scripts import spot_pickbias_finish as finish
from scripts import spot_pickbias_overlay as guard
from scripts import spot_pickbias_replay as replay
from scripts import spot_stress_readout as audit


def test_filtered_cash_does_not_become_a_positive_result():
    t = np.arange(0, 8, dtype=np.int64) * 4 * guard.HOUR
    mask = np.ones(8, dtype=bool)
    empty = np.zeros((8, 8), dtype=bool)
    view = {"flags": empty, "pred": empty.astype(float), "margin": empty.astype(float)}
    books = {level: {"net": -0.25} for level in audit.LEVELS}
    rows = {level: [{"time": 0, "index": 0, "net": -0.25}] for level in audit.LEVELS}

    def never(*_args):
        raise AssertionError("unexpected price read")

    result, subset = guard.settlement(books, rows, never, view, t, mask)
    assert subset == {"base": [], "stress": []}
    assert result["base"]["tickets"] == 0 and result["base"]["net"] == 0
    assert result["exclusions"]["base_ex"] is None
    assert result["exclusions"]["robust"] is False
    assert result["excluded"]["base"]["avoided_loss"] == 0.25
    assert finish.fmt(None) == "样本不足"
    view["flags"][4, 1] = True
    with pytest.raises(ValueError, match="ticket mismatch"):
        guard.settlement(books, rows, never, view, t, mask)


def test_identical_time_different_instrument_fails_attribution():
    r = {"assets": list("ABCDEFGH"), "selection": {"conditional": {"trades": 1}}}
    flags = np.zeros((1, 8), dtype=bool)
    flags[0, 1] = True
    fake = [
        {"time": 0, "asset": "A", "index": 0, "level": "base", "arm": "conditional"}
    ]
    with pytest.raises(ValueError, match="wrong clock or coin"):
        replay.checked_rows(
            r, fake, np.array([0]), np.array([True]), {"flags": flags}, "conditional"
        )
