import numpy as np
import pytest

from scripts import spot_filter_diagnosis as diag
from scripts import spot_filter_eval as ev
from scripts import spot_filter_train as fit
from scripts import spot_netprofit_train as tr


def test_block_weighting_and_equal_class_risk():
    g = np.array([0, 0, 0, 1, 1])
    y = np.array([60, 49, -30, 100, -100], dtype=float)
    lab = fit.labels(y, y < -50, g)
    m = lab[:, 3]
    np.testing.assert_allclose(m[g == 0].sum(), m[g == 1].sum())
    np.testing.assert_array_equal(lab[:, 1], [1, 0, 0, 1, 0])
    np.testing.assert_allclose((m * lab[:, 4] * lab[:, 1]).sum(), len(y) / 2)
    np.testing.assert_allclose(
        lab[:, 0], (0.75 * tr.after_cost(y, 0.0015) + 0.25 * tr.after_cost(y, 0.003)) / 150, rtol=1e-6
    )
    with pytest.raises(ValueError):
        fit.labels(y + 999, y < 0, g)


def test_ranker_ignores_policy_and_truth_and_penalizes_downside():
    x = np.zeros((2, 64))
    scale = np.full(2, 100.0)
    a = np.array([1.0, 2.0])
    old = {"pred": a, "sd": a, "up": a / 2, "loss": a / 2}
    net = {"net": a, "net_sd": a, "up": a / 2, "loss": a / 2, "prob_beats_cost": a / 2}
    p = {"old": old, "net": net}
    ref = fit.features(x, scale, p)
    net.update({"buy": np.array([0.0, 1.0]), "truth": a * 900})
    np.testing.assert_array_equal(ref, fit.features(x, scale, p))
    assert ref.shape == (2, 74)
    assert (
        fit.quality(np.array([[0.1, 0.3, -2.0], [0.1, 0.3, 2.0]]))[0]
        > fit.quality(np.array([[0.1, 0.3, 2.0]]))[0]
    )


def test_prior_rejection_is_exact_including_policy_boundary():
    v = {
        "net_net": np.array([3.0, 1.0, 3.0, 3.0]),
        "net_net_sd": np.ones(4),
        "net_up": np.array([0.6, 0.7, 0.5, 0.7]),
        "net_buy": np.array([0.5, 0.0, 0.0, 0.51]),
        "net_flag": np.array([False, False, False, True]),
    }
    np.testing.assert_array_equal(diag.rejected(v), [True, False, False, False])
    v["net_flag"][3] = False
    with pytest.raises(ValueError):
        diag.rejected(v)


def toy_batch():
    at = np.array([1719792000000, 1719806400000], dtype=np.int64)
    paths = np.full((2, 241, 8), 100.0)
    paths[:, 80, :] = 97
    paths[:, -1, :] = [102.0, 99.0, 100.0, 101.0, 99.0, 103.0, 104.0, 102.0]
    v = {
        "timestamp": np.repeat(at, 8),
        "truth": ((paths[:, -1] / 100 - 1) * 1e4).ravel(),
        "drop": np.ones(16, dtype=bool),
    }
    for name in ("old", "net"):
        v.update(
            {
                name + "_pred": np.full(16, 120.0),
                name + "_net": np.full(16, tr.after_cost(120.0, tr.SLIP)),
                name + "_sd": np.full(16, 10.0),
                name + "_up": np.full(16, 0.75),
                name + "_loss": np.full(16, 0.1),
                name + "_flag": np.zeros(16, dtype=bool),
            }
        )
    v["net_net_sd"] = np.ones(16)
    v["old_flag"][[0, 1, 8, 9]] = True
    return at, paths, v, ("old", "net")


@pytest.mark.parametrize("cut", [-1.0, 0.5, 2.0])
def test_disjoint_minute_books_even_with_no_trades(cut):
    batch = ev.arm(toy_batch(), np.tile([1.0, 0.0], 8), cut)
    report = ev.ev.report(batch)
    result = ev.reconciliation(report)
    assert result["base"]["retained"] == {-1.0: 1.0, 0.5: 0.5, 2.0: 0.0}[cut]
    if cut == 0.5:
        a = ev.book(report, "filter", "base")
        assert a["tickets"] == 2 and a["net"] > 0 and a["drawdown_pct"] > 0
        assert ev.book(report, "filter", "stress")["net"] < a["net"]
        assert ev.book(report, "rejected", "base")["net"] < 0
        assert result["base"]["same_ticket_hours_excess"] > 0
    if cut == 2.0:
        assert ev.book(report, "filter", "base")["net"] is None
    assert not ev.gate({"month": report}, report)["passed"]
    ev.book(report, "old", "stress")["fee"] += 1
    with pytest.raises(ValueError):
        ev.reconciliation(report)


def test_archive_scope_rejects_held_out_for_fit():
    with pytest.raises(ValueError, match="wrong role"):
        fit.data.prices({"fit": ["2024-05"]}, "no fixture", "2024-07", "fit")


def test_nonfinite_or_empty_export_fails_closed():
    with pytest.raises(ValueError):
        fit.quality(np.array([[0.0, 0.0, np.nan]]))
    with pytest.raises(ValueError):
        fit.scores([], np.zeros((2, 74)))
