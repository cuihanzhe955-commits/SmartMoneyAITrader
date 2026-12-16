import numpy as np
import pytest

from scripts import spot_edge_eval as score
from scripts import spot_payoff_archives as archives
from scripts import spot_payoff_ledger as ledger
from scripts import spot_shadow_horizon_score as pricing
from scripts.spot_netprofit_train import SLIP, after_cost


def _case():
    p = {
        "assets": [
            "AUSDT",
            "BUSDT",
            "BTCUSDT",
            "CUSDT",
            "ETHUSDT",
            "DUSDT",
            "EUSDT",
            "FUSDT",
        ],
        "arms": list(ledger.ARMS),
        "months": ["2026-01", "2026-02"],
    }
    stamps = np.array([1767326400000, 1770004800000], dtype=np.int64)
    paths = np.full((2, 241, 8), 100.0)
    paths[0, -1, 0] = 103
    paths[0, 120, 1] = 94
    paths[0, -1, 1] = 108
    paths[1, -1, 0] = 98
    v = {
        "timestamp": stamps.repeat(8),
        "truth": (1e4 * (paths[:, -1] / paths[:, 0] - 1)).ravel(),
        "observed_adverse": (1e4 * (1 - paths.min(axis=1) / paths[:, 0])).ravel(),
        "eligible": np.tile([True, True, False, True, False, True, True, True], 2),
        "role_unfamiliar": np.zeros(16, dtype=bool),
        "payoff_pred": np.array(
            [90, 150, 500, 120, 600, 90, 150, 90, *([0] * 8)], dtype=float
        ),
        "payoff_excess": np.zeros(16),
        "tail_excess": np.zeros(16),
        **{key: np.zeros(16) for key in ledger.PROBABILITIES},
    }
    v["payoff_pred"][8] = 100
    for arm, rows in {
        "old": [0, 3, 8],
        "old_one": [0, 8],
        "roles_memory": [0, 8],
        "joint": [0],
        "payoff": [1, 8],
    }.items():
        v[arm + "_flag"] = np.zeros(16, dtype=bool)
        v[arm + "_flag"][rows] = True
    v["payoff_net"] = after_cost(v["payoff_pred"], SLIP)
    v["payoff_margin"] = v["payoff_net"].copy()
    return p, stamps, paths, v


def _reference(monkeypatch):
    p, stamps, paths, v = _case()
    month_rows = dict(zip(p["months"], range(len(stamps)), strict=True))
    files = {}

    def independent_paths(config, inventory, month):
        assert config is p and inventory is files
        row = month_rows[month]
        return stamps[row : row + 1], paths[row : row + 1]

    monkeypatch.setattr(archives, "independent_paths", independent_paths)
    totals = {}
    for arm in p["arms"]:
        records = score.entries(stamps, paths, v[arm + "_flag"].reshape(-1, 8))
        totals[arm] = {
            "books": {
                "signal": {
                    level: pricing.ledger(records, "signal", level)
                    for level in score.LEVELS
                }
            }
        }
    return p, stamps, files, v, totals


def test_reconciles_new_tickets_cost_stress_mark_and_best_week(monkeypatch):
    p, stamps, files, v, totals = _reference(monkeypatch)
    result = ledger.reconcile(p, files, v, totals)
    assert result["reconciled"] is True
    assert result["timestamps"] == stamps.tolist()
    for level in score.LEVELS:
        payoff = result["books"]["payoff"][level]
        paired = result["comparison"][level]["roles_memory_to_payoff"]
        assert payoff["tickets"] == 2
        assert payoff["gross"] - payoff["fee"] - payoff["slip"] == pytest.approx(
            payoff["net"]
        )
        assert payoff["trough"]["to_ms"] == stamps[0] + 121 * score.MINUTE
        assert payoff["excluded_best_week"]["tickets"] == 1
        assert payoff["excluded_best_week"]["net"] == pytest.approx(
            paired["common"]["net"]
        )
        assert (
            paired["common"]["n"] == paired["removed"]["n"] == paired["added"]["n"] == 1
        )
        assert paired["replacements"] == 1
        assert paired["delta"] == pytest.approx(
            paired["added"]["net"] - paired["removed"]["net"]
        )
    assert (
        result["books"]["payoff"]["stress"]["net"]
        < result["books"]["payoff"]["base"]["net"]
    )


@pytest.mark.parametrize(
    "guard", ["tail_extreme", "role_mixed", "fresh_extreme", "payoff_extreme"]
)
def test_each_guard_blocks_at_exact_threshold(guard):
    _, _, _, v = _case()
    v[guard][1] = np.nextafter(0.25, 0.0)
    assert ledger._payoff_mask(v, (2, 8))[0, 1]
    v[guard][1] = 0.25
    with pytest.raises(ValueError, match="payoff_flag differs"):
        ledger._payoff_mask(v, (2, 8))


def test_margin_takes_larger_risk_from_either_model_and_rejects_zero():
    _, _, _, v = _case()
    v["role_unfamiliar"][[3, 6]] = True
    v["payoff_loss"][1], v["tail_loss"][1] = 0.01, 0.9
    v["payoff_excess"][1], v["tail_excess"][1] = 700.0, 20.0
    v["payoff_margin"][1] -= 12.5 * 0.9
    v["payoff_margin"][1] -= 0.05 * 700.0
    net = v["payoff_net"][8]
    v["tail_excess"][8] = net / 0.05
    assert net == 0.05 * v["tail_excess"][8]
    v["payoff_margin"][8] = 0.0
    v["payoff_flag"][8] = False
    assert np.flatnonzero(ledger._payoff_mask(v, (2, 8))).tolist() == [1]


@pytest.mark.parametrize(
    ("field", "idx", "value", "diagnostic"),
    [
        ("payoff_net", 1, 200.0, "payoff_net differs"),
        ("payoff_margin", 1, 200.0, "payoff_margin differs"),
        ("role_unfamiliar", 1, True, "payoff_flag differs"),
        ("eligible", 2, True, "context eligibility"),
        ("observed_adverse", 1, 0.0, "observed_adverse differs"),
        ("joint_flag", 8, True, "joint added a ticket"),
    ],
)
def test_mismatched_evidence_fails_closed(monkeypatch, field, idx, value, diagnostic):
    p, _, files, v, totals = _reference(monkeypatch)
    v[field][idx] = value
    if field == "joint_flag":
        v["roles_memory_flag"][idx] = False
    with pytest.raises(ValueError, match=diagnostic):
        ledger.reconcile(p, files, v, totals)


@pytest.mark.parametrize(
    ("metric", "diagnostic"),
    [
        ("fee", "mismatch fee"),
        ("drawdown_pct", "mismatch drawdown_pct"),
        ("without_best_week", "mismatch without_best_week"),
    ],
)
def test_rejects_corrupt_settlement_totals(monkeypatch, metric, diagnostic):
    p, _, files, v, totals = _reference(monkeypatch)
    totals["payoff"]["books"]["signal"]["stress"][metric] += 1
    with pytest.raises(ValueError, match=diagnostic):
        ledger.reconcile(p, files, v, totals)
