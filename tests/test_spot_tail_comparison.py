"""Independent accounting and shadow veto regressions. Synthetic data only."""

import numpy as np
import pytest

from scripts import spot_analogy_eval as evaluation
from scripts import spot_tail_comparison as audit
from scripts import spot_tail_summary as report


def case():
    times = np.array([1767225600000, 1767830400000])
    path = np.full((2, 241, 8), 100.0)
    selected = np.zeros((2, 8), bool)
    return times, path, selected


def test_ledger_peak_and_trough_are_minute_marks_even_across_weeks():
    t, x, f = case()
    f[:, 1] = True
    x[0, 9, 1] = 130.0
    x[1, 13, 1] = 62.0
    x[1, -1, 1] = 105.0
    b, v = audit.ledger(t, x, f, 0.0015)
    ratio = (1 - 0.0015) * 0.999 / 1.0015 / 1.001
    peak = 400 + 25 * (1.30 * ratio - 1)
    trough = 400 + 25 * (ratio - 1) + 25 * (0.62 * ratio - 1)
    assert b["drawdown_pct"] == pytest.approx((1 - trough / peak) * 100)
    assert b["trough"]["from_ms"] == t[0] + 10 * 60_000
    assert b["trough"]["to_ms"] == t[1] + 14 * 60_000
    assert b["cash"] == pytest.approx(400 + 25 * (ratio * 2.05 - 2))
    assert b["without_best_week"] == pytest.approx(v[0, 1])
    assert b["active_weeks"] == 2 and b["wins"] == 1


def test_no_entries_cash_is_flat_not_a_profitable_trade():
    t, x, f = case()
    b, v = audit.ledger(t, x, f, 0.003)
    assert b["cash"] == 400 and b["status"] == "cash_only" and b["tickets"] == 0
    assert b["mean"] is None and b["without_best_week"] is None and not v.any()
    assert b["net"] == b["drawdown_pct"] == 0


def test_equivalent_uni_fills_reconcile_and_stress_uses_fixed_units():
    t, x, f = case()
    x[0, 0, 7], x[0, -1, 7] = 3.826, 3.494
    f[0, 7] = True
    base, _ = audit.ledger(t, x, f, 0.0015)
    stress, _ = audit.ledger(t, x, f, 0.003)
    assert base["net"] == pytest.approx(-2.283235806591648)
    assert stress["net"] == pytest.approx(-2.3548059766340756)
    assert stress["gross"] == base["gross"]
    assert stress["slip"] == pytest.approx(base["slip"] * 2)


@pytest.mark.parametrize("slot", [2, 4])
def test_context_assets_ineligible(slot):
    t, x, f = case()
    f[0, slot] = True
    with pytest.raises(ValueError):
        audit.ledger(t, x, f, 0.0015)


def test_overlap_and_realized_price_gaps_fail_closed():
    t, x, f = case()
    f[0, 0] = True
    t[1] = t[0] + 239 * 60_000
    with pytest.raises(ValueError):
        audit.ledger(t, x, f, 0.0015)
    x[0, 1, 0] = np.nan
    t[1] += 60_000
    with pytest.raises(ValueError):
        audit.ledger(t, x, f, 0.0015)


def test_paired_opportunity_cost_does_not_count_shared_trade():
    before = np.array([[1.0, -3.0, 0.0], [0.0, 2.0, 0.0]])
    after = np.array([[1.0, 0.0, 1.5], [0.0, 0.0, 0.0]])
    r = audit.paired(before != 0, after != 0, before, after)
    assert r["common"]["n"] == 1 and r["replacements"] == 1
    assert r["removed"]["n"] == 2 and r["removed"]["losses"] == -3
    assert r["removed"]["gains"] == 2 and r["delta"] == 2.5
    after[0, 0] += 1
    with pytest.raises(ValueError):
        audit.paired(before != 0, after != 0, before, after)


def test_brier_compared_on_all_eligible_rows_not_just_buys():
    y = np.array([True, False, True, False])
    pred = np.array([0.5, 0.2, 0.1, 0.5])
    r = evaluation.brier(y, pred, pred >= 0.25)
    assert r["brier"] == pytest.approx((0.25 + 0.04 + 0.81 + 0.25) / 4)
    assert r["missed"] == r["false_alarms"] == r["hit"] == 1
    assert r["precision"] == r["recall"] == 0.5


def test_inference_only_shadow_never_adds_trades():
    t, x, f = case()
    eligible = np.ones_like(f)
    eligible[:, [2, 4]] = False
    v = {
        "tail_flag": f.ravel(),
        "eligible": eligible.ravel(),
        "observed_adverse": np.zeros(16),
        "tail_extreme": np.zeros(16),
    }
    with pytest.raises(ValueError, match="invented trade"):
        evaluation.assess(
            t,
            x,
            v,
            {},
            np.zeros(12),
            np.zeros(12),
            np.zeros(12, bool),
            np.ones(12, bool),
        )


def test_cluster_interval_uses_dates_not_number_of_rows():
    t, _, _ = case()
    ids = t.repeat(6)
    err = np.array([-0.1, 0.2]).repeat(6)
    r = evaluation.week_interval(ids, err)
    assert r["weeks"] == 2 and r["delta"] == pytest.approx(0.05)
    assert r["interval95"] == pytest.approx([-0.1, 0.2])


def test_monthly_turnover_matches_only_active_months():
    t, _, before = case()
    before[0, [0, 1]] = True
    after = np.zeros_like(before)
    after[1, 5] = True
    truth = np.zeros(before.shape)
    truth[1, 5] = 100
    r = report.fixed_budget(t, before, after, truth)
    assert r["matched_tickets"] == 1
    assert r["delta"] == pytest.approx(0.25 * 0.9985 * 0.999 / 1.0015 / 1.001)
    t[1] += 35 * 86_400_000
    separate = report.fixed_budget(t, before, after, truth)
    assert separate["matched_tickets"] == 0 and separate["delta"] is None


def test_explain_all_six_outcomes_without_double_counting():
    v = {
        "eligible": np.array([1, 1, 0, 1, 0, 1, 1, 1], bool),
        "tail_net": np.array([-1, 1, 400, 8, 100, 20, 30, 40.0]),
        "tail_loss": np.full(8, 0.4),
        "tail_flag": np.array([0, 0, 0, 0, 0, 0, 0, 1], bool),
        "tail_excess": np.array([0, 0, 0, 80, 0, 0, 0, 0.0]),
        "tail_extreme": np.array([0, 0, 0, 0, 0, 0.25, 0, 0.0]),
        "truth": np.zeros(8),
        "observed_adverse": np.zeros(8),
    }
    counts = report.classify(v)
    assert len(counts) == 6 and all(x["n"] == 1 for x in counts.values())
    v["tail_flag"][7] = False
    with pytest.raises(ValueError, match="reconstruction"):
        report.classify(v)
