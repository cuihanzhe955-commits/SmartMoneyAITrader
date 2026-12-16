"""scripts.weekly_learning_progress 合成单元测试（纯内存投影，无外部 I/O）。"""
from datetime import date, timedelta
import math
import pytest

from scripts.weekly_learning_progress import compact, project

TIERS = ("base", "stress", "severe")


def _arm(net, *, fee=1.0, slippage=0.5, dd=2.0, capital=5000.0, valid=True):
    return {"valid": valid, "net": net, "gross": net + fee + slippage,
            "fee": fee, "slippage": slippage, "dd": dd, "turnover": 999.0,
            "weeks": [{"net": net, "capital": capital, "cost": fee + slippage, "initial": 10_000.0}]}


def _receipt(ver="v1", day="2026-10-04", *, nets=None, capital=5000.0, reconciled=True):
    avail = (date.fromisoformat(day) + timedelta(days=9)).isoformat()
    nets = nets or {"base": (12.0, 4.0, 2.0), "stress": (9.0, 3.0, 1.0), "severe": (5.0, 2.0, 0.0)}
    cases = {t: {"books": {}, "totals": {
        "ai": _arm(nets[t][0], capital=capital), "previous": _arm(nets[t][1], capital=capital),
        "half": _arm(nets[t][2], capital=capital)}} for t in TIERS}
    for value in cases.values():
        for book in value["totals"].values():
            book["weeks"][0]["start"] = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    return {"version": ver, "decision": day, "outcome_available": avail,
            "reconciled": reconciled, "development_only": True, "cases": cases}


def test_compact_valid_and_all_tiers_and_invalid_receipt():
    out = compact(_receipt())
    assert set(out) == {"version", "decision", "outcome_available", "reconciled", "cases"}
    assert out["reconciled"] is True
    for t in TIERS:
        assert set(out["cases"][t]) == {"ai", "previous", "half"}
        assert set(out["cases"][t]["ai"]) == {"net", "fee", "slippage", "dd", "capital"}
        assert out["cases"][t]["ai"]["capital"] == 5000.0
    bad = _receipt(reconciled=False)
    bad["cases"]["severe"]["totals"]["ai"] = {"valid": False}
    inv = compact(bad)
    assert inv["reconciled"] is False and inv["cases"] == {}


@pytest.mark.parametrize("mutator", [
    lambda r: r.update(development_only=False),
    lambda r: r.update(released=True),
    lambda r: r.update(outcome_available="2026-10-12"),
    lambda r: r.update(decision="2026-02-30"),
    lambda r: r.update(reconciled=1),
    lambda r: r.update(reconciled=False),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("valid", 1),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("valid", False),
    lambda r: r["cases"]["base"]["totals"].pop("half"),
    lambda r: r["cases"].pop("severe"),
    lambda r: r["cases"]["stress"]["totals"]["ai"].__setitem__("gross", 999.0),
    lambda r: r["cases"]["stress"]["totals"]["half"]["weeks"][0].__setitem__("capital", 5000.1),
    lambda r: r["cases"]["stress"]["totals"]["previous"]["weeks"][0].__setitem__("initial", 9_999),
    lambda r: r["cases"]["base"]["totals"]["ai"]["weeks"][0].__setitem__("start", "2026-10-06"),
    lambda r: r["cases"]["severe"]["totals"]["half"]["weeks"][0].__setitem__("cost", 1.03),
    lambda r: r["cases"]["base"]["totals"]["previous"]["weeks"][0].__setitem__("net", 2),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("fee", -0.1),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("net", math.nan),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("dd", math.inf),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("net", True),
    lambda r: r["cases"]["base"]["totals"]["ai"].__setitem__("weeks", []),
])
def test_compact_rejects_violations(mutator):
    rec = _receipt()
    mutator(rec)
    with pytest.raises(ValueError):
        compact(rec)


def test_project_empty_pending_all_tiers_and_dedup_latest_first():
    assert project([], [], "base") == {"rows": [], "issued": 0, "pending": 0, "invalid": 0,
                                       "settled": 0, "vs_previous": None, "vs_half": None}
    versions = [("v1", "2026-10-04"), ("v2", "2026-10-11"), ("v3", "2026-10-18")]
    immature = project(versions, [], "stress")
    assert (immature["issued"], immature["pending"], immature["settled"]) == (3, 3, 0)
    assert immature["vs_previous"] is None and immature["vs_half"] is None
    assert [r["decision"] for r in immature["rows"]] == ["2026-10-18", "2026-10-11", "2026-10-04"]
    assert all(r["state"] == "pending" and set(r) == {"decision", "state"} for r in immature["rows"])
    c1 = compact(_receipt("v1", "2026-10-04"))
    c2 = compact(_receipt("v2", "2026-10-11", nets={
        "base": (6.0, 2.0, 4.0), "stress": (11.0, 5.0, 3.0), "severe": (7.0, 4.0, 6.0)}))
    for tier, exp_prev, exp_half in [("base", 6.0, 6.0), ("stress", 6.0, 8.0), ("severe", 3.0, 3.0)]:
        res = project(versions, [c1, c2], tier)
        assert (res["issued"], res["pending"], res["invalid"], res["settled"]) == (3, 1, 0, 2)
        assert res["vs_previous"] == pytest.approx(exp_prev) and res["vs_half"] == pytest.approx(exp_half)
        assert [r["decision"] for r in res["rows"]] == ["2026-10-18", "2026-10-11", "2026-10-04"]
        assert [r["state"] for r in res["rows"]] == ["pending", "ok", "ok"]
        assert set(res["rows"][0]) == {"decision", "state"}
        assert set(res["rows"][1]) == {"decision", "state", "ai", "previous", "half"}


def test_project_invalid_week_zeros_out_means():
    versions = [("v1", "2026-10-04"), ("v2", "2026-10-11")]
    c1 = compact(_receipt("v1", "2026-10-04"))
    bad = _receipt("v2", "2026-10-11", reconciled=False)
    bad["cases"]["base"]["totals"]["previous"] = {"valid": False}
    res = project(versions, [c1, compact(bad)], "base")
    assert (res["issued"], res["pending"], res["invalid"], res["settled"]) == (2, 0, 1, 1)
    assert res["vs_previous"] is None and res["vs_half"] is None
    assert res["rows"][0] == {"decision": "2026-10-11", "state": "invalid"}
    assert res["rows"][1]["state"] == "ok"


@pytest.mark.parametrize("versions,rows,tier", [
    ([("v1", "2026-10-04"), ("v1", "2026-10-11")], [], "base"),
    ([("v1", "2026-10-04"), ("v2", "2026-10-04")], [], "base"),
    ([("v1", "2026-10-11"), ("v2", "2026-10-04")], [], "base"),
    ([("v1", "2026-10-04"), ("v2", "2026-10-18")], [], "base"),
    ([("v1", "2026-10-04")], [compact(_receipt("v2", "2026-10-04"))], "base"),
    ([("v1", "2026-10-04"), ("v2", "2026-10-11")], [compact(_receipt("v2", "2026-10-11"))], "base"),
    ([("v1", "2026-10-04")], [compact(_receipt("v1", "2026-10-04")), compact(_receipt("v2", "2026-10-11"))], "base"),
    ([("v1", "2026-10-04")], {"v1": compact(_receipt("v1", "2026-10-04"))}, "base"),
    ([("v1", "2026-10-04")], [compact(_receipt("v1", "2026-10-04"))], "unknown"),
])
def test_project_rejects_bad_sequences_and_unpaired_scores(versions, rows, tier):
    with pytest.raises(ValueError):
        project(versions, rows, tier)
