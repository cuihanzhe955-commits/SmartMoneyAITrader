from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import spot_edge_eval as score
from scripts import spot_severity_ledger as ledger
from scripts import spot_shadow_horizon_score as pricing


def _daily_zip(period, *, bad_close=False):
    start = ledger._start(period) * 1_000_000
    rows = []
    for index in range(1440):
        opening = start + index * ledger.MINUTE_US
        closing = opening + ledger.MINUTE_US - 1
        if bad_close and index == 719:
            closing += 1
        rows.append(f"{opening},100,101,99,100,1,{closing},100,2,0,0,0\n")
    blob = BytesIO()
    with ZipFile(blob, "w") as archive:
        archive.writestr("fixture.csv", "".join(rows))
    blob.seek(0)
    return blob


def test_daily_read_rejects_incorrect_close_time_and_date():
    day = "2026-12-03"
    actual = ledger._minute_closes(_daily_zip(day), "fixture", day)
    np.testing.assert_array_equal(actual, np.full(1440, 100.0))
    with pytest.raises(ValueError, match="minute clock mismatch"):
        ledger._minute_closes(_daily_zip(day, bad_close=True), "fixture", day)
    with pytest.raises(ValueError, match="minute clock mismatch"):
        ledger._minute_closes(_daily_zip(day), "fixture", "2026-12-04")


def test_month_grid_starts_after_warmup_and_respects_forward_boundary():
    closes = np.tile(np.arange(1, 2161, dtype=float)[:, None], 8)
    stamps, paths = ledger._month_paths(closes, "2026-12")
    start = ledger._start("2026-12") * 1000
    assert stamps.tolist() == [start + 1680 * ledger.MINUTE_MS]
    assert paths.shape == (1, 241, 8)
    np.testing.assert_array_equal(paths[0, :, 0], np.arange(1681, 1922, dtype=float))


def _case():
    stamps = np.array([0, 7 * 24 * 60 * ledger.MINUTE_MS], dtype=np.int64)
    paths = np.full((2, 241, 8), 100.0)
    paths[0, 120, 0] = 95
    paths[0, -1, 0] = 103
    paths[1, -1, 0] = 98
    masks = {arm: np.zeros((2, 8), bool) for arm in ledger.ARMS}
    for flags in masks.values():
        flags[:, 0] = True
    masks["joint"][1, 0] = False
    v = {
        "timestamp": stamps.repeat(8),
        "truth": (1e4 * (paths[:, -1] / paths[:, 0] - 1)).ravel(),
        "observed_adverse": (1e4 * (1 - paths.min(axis=1) / paths[:, 0])).ravel(),
        **{arm + "_flag": flags.ravel() for arm, flags in masks.items()},
    }
    return stamps, paths, masks, v


@pytest.mark.parametrize(
    "defect", ("timestamp", "truth", "observed_adverse", "context", "added")
)
def test_mismatched_inputs_fail_closed(defect):
    stamps, paths, masks, v = _case()
    if defect == "context":
        v["old_flag"][2] = True
        message = "context trading"
    elif defect == "added":
        masks["joint"][1, 1] = True
        message = "added a ticket"
    else:
        v[defect][0] += 1
        message = "differs from rebuilt minute paths"
    with pytest.raises(ValueError, match=message):
        ledger._masks(v, stamps, paths)


def test_books_reconcile_cost_drawdown_and_week_and_expose_veto_delta():
    stamps, paths, masks, v = _case()
    assert set(ledger._masks(v, stamps, paths)) == set(ledger.ARMS)
    totals = {}
    for arm, mask in masks.items():
        entries = score.entries(stamps, paths, mask)
        signal = {
            level: pricing.ledger(entries, "signal", level)
            for level in ledger.comparison.LEVELS
        }
        totals[arm] = {"books": {"signal": signal}}

    books, changes = ledger._books(stamps, paths, masks, totals)
    for level in ledger.comparison.LEVELS:
        role = books["roles_memory"][level]
        result = changes[level]["roles_memory_to_joint"]
        assert role["trough"]["to_ms"] == 121 * ledger.MINUTE_MS
        assert role["excluded_best_week"]["tickets"] == 1
        assert role["excluded_best_week"]["net"] == pytest.approx(
            role["without_best_week"]
        )
        assert result["removed"]["n"] == 1
        assert result["removed"]["net"] < 0
        assert result["added"]["n"] == 0
        assert result["delta"] == pytest.approx(-result["removed"]["net"])
        assert books["joint"][level]["fee"] < role["fee"]

    totals["joint"]["books"]["signal"]["base"]["fee"] += 1
    with pytest.raises(ValueError, match="mismatch fee"):
        ledger._books(stamps, paths, masks, totals)
