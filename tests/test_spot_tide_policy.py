"""Synthetic integration tests for the frozen spot forecast and ledger ablation."""

import numpy as np
import pytest

from scripts import spot_anchor_policy as anchor
from scripts import spot_peer_policy as peer
from scripts import spot_swing_ledger as ledger
from scripts import spot_tide_model as model
from scripts import spot_tide_policy as policy

MONDAY = 1_767_571_200_000  # 2026-01-05 00:00 UTC
HOUR = 3_600_000


def test_attribution_reconciles_multiweek_ledgers_by_cost_level():
    stamps = MONDAY + HOUR * np.array([0, 12, 168, 180], dtype=np.int64)
    paths = np.full((4, 721, 8), 100.0)
    paths[[0, 1, 3], -1, 0] = [103, 98, 101]
    paths[2, -1, 1] = 103
    old_flags = np.zeros((4, 8), dtype=bool)
    new_flags = old_flags.copy()
    old_flags[[0, 1, 2], 0] = True
    new_flags[[0, 3], 0] = True
    new_flags[2, 1] = True

    old, new, expected = [], [], {}
    for level, slip in (("base", ledger.BASE_SLIP), ("stress", ledger.STRESS_SLIP)):
        old_book, before = ledger.settle(stamps, paths, old_flags, slip)
        new_book, after = ledger.settle(stamps, paths, new_flags, slip)
        for tickets, output in ((before, old), (after, new)):
            output.extend(
                dict(row, asset="AB"[row["index"]], level=level) for row in tickets
            )
        removed = before[1]["net"]
        switched = after[1]["net"] - before[2]["net"]
        added = after[2]["net"]
        expected[level] = (added, removed, switched, new_book["net"] - old_book["net"])

    for level, (added, removed, switched, gain) in expected.items():
        got = policy.attribution(old, new, level)
        assert got["added"] == got["removed"] == got["reranked"] == 1
        assert got["unchanged_clock"] == 2
        assert got["added_net"] == pytest.approx(added)
        assert got["removed_net"] == pytest.approx(removed)
        assert got["reranked_gain"] == pytest.approx(switched)
        assert got["gain"] == pytest.approx(gain)
        assert got["weekly"] == pytest.approx(
            {"2026-W02": -removed, "2026-W03": added + switched}
        )
        assert got["strongest_week"] == "2026-W03"
        assert got["gain_ex_top"] == pytest.approx(-removed)
    assert expected["base"][0] > expected["stress"][0]


@pytest.mark.parametrize(
    ("new_rows", "message"),
    [
        ([{}, {}], "duplicate ticket time"),
        ([{"net": 2.0}], "identical order, inconsistent amount"),
        ([{"net": float("nan")}], "identical order, inconsistent amount"),
        ([{"week": "2026-W03"}], "unaligned ISO week"),
    ],
)
def test_attribution_rejects_malformed_matched_rows(new_rows, message):
    row = {
        "time": MONDAY,
        "week": "2026-W02",
        "asset": "A",
        "net": 1.0,
        "level": "base",
    }
    with pytest.raises(ValueError, match=message):
        policy.attribution([row], [dict(row, **patch) for patch in new_rows], "base")


def test_attribution_reports_no_evidence_for_empty_or_single_week_sample():
    blank = policy.attribution([], [], "base")
    assert blank == {
        "added": 0,
        "removed": 0,
        "unchanged_clock": 0,
        "reranked": 0,
        "added_net": 0.0,
        "removed_net": 0.0,
        "reranked_gain": 0.0,
        "gain": 0.0,
        "strongest_week": None,
        "gain_ex_top": None,
        "weekly": {},
    }
    ticket = {
        "time": MONDAY,
        "week": "2026-W02",
        "asset": "A",
        "net": 1.0,
        "level": "base",
    }
    assert policy.attribution([], [ticket], "base")["gain_ex_top"] is None
    assert policy.attribution([], [ticket], "stress") == blank


def test_market_metrics_match_the_six_target_truth_and_training_prior():
    v = {
        "swing_truth": np.repeat([30.0, -10, 0, 20, 40], 8),
        "anchor_pred": np.repeat([40.0, 20, 5, -5, -2], 8),
        "tide_pred": np.repeat([20.0, 5, 9, 23, 32], 8),
        "tide_market_up": np.repeat([0.51, 0.2, 0.5, 0.49, 0.9], 8),
    }
    for key in ("swing_truth", "anchor_pred", "tide_pred"):
        v[key].reshape(-1, 8)[:, [0, 1]] += [-5, 5]
    old_debit = np.array([5, 0, 5, 0, 0])
    new_debit = np.array([5, 8, 10, 2, 2])
    expected = {
        "timestamps": 5,
        "prior": 0.4,
        "peer": 0.4,
        "tide": 1.0,
        "sign_head": 0.8,
        "up_share": 0.6,
        "prior_probability": 0.2,
        "tide_mae": 6.8,
        "peer_mae": 20.4,
    }
    assert policy.market_metrics(v, old_debit, new_debit, 0.2) == pytest.approx(
        expected
    )
    for key in ("swing_truth", "anchor_pred", "tide_pred"):
        v[key].reshape(-1, 8)[:, [2, 4]] = [99_000, -100_000]
    assert policy.market_metrics(v, old_debit, new_debit, 0.2) == pytest.approx(
        expected
    )
    assert policy.market_metrics(v, old_debit, new_debit, 0.8)["prior"] == 0.6


@pytest.fixture
def panel():
    stamps = MONDAY + HOUR * np.arange(4, dtype=np.int64) * 4
    n = len(stamps) * 8
    v = {
        key: np.zeros(n)
        for key in (*anchor.SAFETY, "anchor_loss", "anchor_excess", "anchor_extreme")
    }
    v["eligible"] = anchor.old.scope(n)
    for field in ("roles_memory_flag", "joint_flag", "payoff_flag"):
        v[field] = np.zeros(n, dtype=bool)
    v["role_unfamiliar"] = np.tile(
        [False, False, False, False, False, False, True, False], len(stamps)
    )
    v["anchor_extreme"][5::8] = 0.25
    v["anchor_pred"] = np.full(n, -50.0)
    v["tide_pred"] = np.tile([150.0, 110, 500, 50, 500, 310, 310, 30], len(stamps))
    v["peer_rank"] = np.tile([0.0, 1, 96, 97, 96, 99, 98, 0], len(stamps))
    v["tide_market"] = np.full(n, 80.0)
    v["tide_market_up"] = np.full(n, 0.8)
    v["tide_win"] = np.full(n, 0.75)
    v["tide_stress_win"] = np.full(n, 0.65)
    v["anchor_bear"] = np.full(n, 0.2)
    v["anchor_neutral"] = np.full(n, 0.3)
    v["anchor_bull"] = np.full(n, 0.5)
    v["swing_environment"] = np.full(n, 2, dtype=int)
    paths = np.full((len(stamps), 721, 8), 100.0)
    paths[:, -1, [0, 1]] = [101, 103]
    v["swing_truth"] = 10_000 * (paths[:, -1].ravel() / paths[:, 0].ravel() - 1)
    v["swing_adverse"] = np.zeros(n)
    return v, stamps, paths


def test_forecast_view_only_replaces_price_fields(panel):
    v, _, _ = panel
    view = policy.forecast_view(v)
    assert view["anchor_pred"] is v["tide_pred"]
    assert view["anchor_common"] is v["tide_market"]
    np.testing.assert_array_equal(
        view["anchor_alpha"], v["tide_pred"] - v["tide_market"]
    )
    for field in (
        *anchor.SAFETY,
        "anchor_extreme",
        "anchor_loss",
        "anchor_excess",
        "peer_rank",
    ):
        assert view[field] is v[field]
    assert np.all(v["anchor_pred"] == -50)

    common = v["tide_market"].copy()
    common[1] += 1
    with pytest.raises(ValueError, match="incorrect forecast grid"):
        policy.forecast_view(dict(v, tide_market=common))


def test_permitted_ranks_only_funded_safe_options_on_the_anchor_clock(panel):
    v, stamps, paths = panel
    debit = np.full(len(stamps), 10.0)
    pred, margin, original, selected, approved = peer.permitted(
        policy.forecast_view(v), stamps, debit
    )
    assert np.argwhere(original).tolist() == [[0, 0], [3, 0]]
    assert np.argwhere(selected).tolist() == [[0, 1], [3, 1]]
    assert (
        approved.tolist()
        == [[True, True, False, False, False, False, False, False]] * 4
    )
    assert pred[3] == 40 and margin[3] < 0 < margin[5]

    assets = tuple("ABCDEFGH")
    prior = {"extreme": 0.1, "market": [0.2, 0.3, 0.5], "up": 0.6}
    direct, result, direct_tickets, tickets, trace = policy.measure(
        stamps, paths, v, debit, assets, prior
    )
    assert trace["steps"]["traded"] == {"rows": 2, "times": 2}
    assert trace["multi"] == result["metrics"]["changed"] == 2
    assert [row["asset"] for row in direct_tickets] == ["A"] * 4
    assert [row["asset"] for row in tickets] == ["B"] * 4
    for level in ("base", "stress"):
        challenger = result["books"][level]
        assert challenger["basket"] == direct["books"][level]["basket"]
        level_tickets = [row for row in tickets if row["level"] == level]
        assert [row["time"] for row in level_tickets] == [stamps[0], stamps[3]]
        assert challenger["book"]["net"] == pytest.approx(
            sum(row["net"] for row in level_tickets)
        )
        for row in level_tickets:
            assert row["allowed"] == ["A", "B"]
            assert row["raw_bp"] == 110.0 and row["feedback_bp"] == 10.0
            assert row["net_bp"] == pytest.approx(model.after_cost(100.0))
    assert (
        result["books"]["base"]["book"]["net"]
        > result["books"]["stress"]["book"]["net"]
    )
