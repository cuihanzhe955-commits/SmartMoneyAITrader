import numpy as np
import pytest

from scripts import spot_calibrated_diagnostics as stats


def test_cluster_repeats_are_fixed_and_symbols_share_a_week():
    weeks = np.arange(12) * 604800000
    values = np.linspace(-10.0, 12.0, len(weeks))
    out = stats.by_week(weeks, values)
    assert out["weeks"] == 12 and out["mean"] == pytest.approx(1)
    assert out == stats.by_week(weeks, values)
    for field in ("weeks", "positive_weeks", "interval_95", "mean"):
        assert stats.by_week(weeks.repeat(8), values.repeat(8))[field] == pytest.approx(out[field])
    assert stats.by_week(weeks[:4], values[:4])["interval_95"] is None


def test_diagnostics_respect_time_and_context_and_do_not_create_tickets():
    n = 8 * 6
    values = {
        "timestamp": (np.arange(6) * 604800000).repeat(8),
        "eligible": ~np.isin(np.arange(n) % 8, [2, 4]),
        "truth": np.zeros(n),
        "drop": np.zeros(n, dtype=bool),
    }
    for role in ("old", "ssl", "raw15", "cal15"):
        values[role + "_pred"] = np.tile([1, 0, 400, 0, 500, 0, 0, 0], 6)
        values[role + "_flag"] = np.zeros(n, dtype=bool)
        values[role + "_loss"] = np.zeros(n)
        values[role + "_up"] = np.ones(n) * 0.5
    values["truth"][::8] = 6
    result = stats.summarize(values)
    assert result["cal15"]["top_minus_basket"]["mean"] == 5
    assert result["cal15"]["signed_bias_common"] is None
    assert result["realized_net_positive_share"] == 0
    assert not values["cal15_flag"].any()
    values["timestamp"][5] += 60_000
    with pytest.raises(ValueError):
        stats.summarize(values)
