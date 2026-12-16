"""Safeguards for separately timed decisions, matched ledgers and two-group intake."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import spot_exitguard_archives as ar
from scripts import spot_exitguard_eval as ev
from scripts import spot_exitguard_policy as policy
from scripts import spot_exitguard_report as report
from scripts import spot_exitguard_run as run


def test_two_independent_panels_only_share_context():
    p = {
        "groups": {k: list(v) for k, v in ar.GROUPS.items()},
        "months": list(ar.MONTHS),
        "targets": list(ar.TARGETS),
    }
    urls = ar.sources(p)
    assert len(urls) == 196 and len(ar.TARGETS) == 12
    assert set(ar.GROUPS["A"]) & set(ar.GROUPS["B"]) == {"BTCUSDT", "ETHUSDT"}
    assert sum(path.parent == ar.ROOT / "public" for path in urls.values()) == 168
    assert all(
        url.startswith("https://data.binance.vision/data/spot/monthly/klines/")
        for url in urls
    )
    for key, assets in ar.GROUPS.items():
        panel = ar.Panel(p, urls, key, None)
        local = {
            **p,
            "assets": list(assets),
            "targets": [a for a in assets if a in ar.TARGETS],
        }
        assert panel.inventory(local) == urls
        with pytest.raises(ValueError):
            panel.inventory({**local, "assets": local["assets"][::-1]})
    wrong = deepcopy(p)
    wrong["groups"]["B"] = p["groups"]["A"]
    with pytest.raises(ValueError):
        ar.sources(wrong)


def test_only_history_stage_allows_network():
    assert [t[0] for t in run.STAGES] == [
        "train",
        "monthly-history",
        "monthly-verification",
    ]
    for name, mod, call, _ in run.STAGES:
        text = run.command(name, mod, call)
        assert ("addaudithook(_offline)" in text) == (name != "monthly-history")
        assert "_worker(False)" in text and "spot_exitguard_" in text
    with pytest.raises(ValueError):
        run.command("monthly-history", "fit", "run()")


def test_early_sales_do_not_remove_or_replace_tickets():
    def row(i, x):
        return {
            "time": i,
            "entry_ms": i + 60000,
            "week": "2026-W49",
            "spent": 25.0,
            "asset": "ABC",
            "level": "base",
            "units": 1.0,
            "index": 0,
            "entry": 24.9,
            "net": x,
            "hold_minutes": 720,
        }

    before = [row(i, x) for i, x in enumerate((1.0, 0.1, -2.0, -3.0))]
    after = [
        {**r, "net": net, "hold_minutes": 240}
        for r, net in zip(before, (0.7, -0.1, 0.2, -1.0), strict=True)
    ]
    effect = ev.paired_detail(before, after)
    assert (
        effect["early"],
        effect["would_win"],
        effect["turned_loss"],
        effect["rescued"],
        effect["blocked_entries"],
    ) == (4, 2, 1, 1, 0)
    assert effect["benefit"] == pytest.approx(4.2)
    assert effect["sacrifice"] == pytest.approx(0.5)
    assert effect["gain"] == pytest.approx(3.7)
    for bad in (
        after[:3],
        [{**r, "asset": "BTC"} for r in after],
        [{**r, "spent": 20.0} for r in after],
        [{**r, "hold_minutes": 480} for r in after],
    ):
        with pytest.raises(ValueError):
            ev.paired_detail(before, bad)


def test_reconciliation_rejects_second_reader_price_drift():
    t = np.array([0], dtype=np.int64)
    curves = np.full((1, 721, 8), 100.0)
    mask = np.zeros((1, 8), bool)
    mask[0, 3] = True
    holding = np.array([240], dtype=np.int64)
    book, rows = ev.ledger.settle(t, curves, mask, 0.0015, holding)
    ev.ledger.verify(book, rows, t, curves, mask, 0.0015, holding)
    curves[0, 121, 3] = 50.0
    with pytest.raises(ValueError):
        ev.ledger.verify(book, rows, t, curves, mask, 0.0015, holding)


def test_failure_gates_and_two_group_report():
    p = {
        "primary": "spread_guard",
        "comparison": "spread",
        "controls": [k for k in policy.NAMES if k != "spread_guard"],
        "targets": ar.TARGETS,
    }
    book = {
        "tickets": 35,
        "net": 2.0,
        "without_best_week": 1.0,
        "weekly": {str(i): 1 for i in range(12)},
        "drawdown_pct": 1.0,
        "fee": 1.0,
        "gross": 4.0,
        "slip": 1.0,
        "return_pct": 0.5,
    }
    books = {k: {level: deepcopy(book) for level in ev.LEVELS} for k in policy.NAMES}
    main = {
        "decisions": 200,
        "assets": ar.GROUPS["A"],
        "books": books,
        "months": {"Jan": books},
        "exit_paired": {
            "spread_guard": {
                level: {
                    k: {"gain": 1.0, "excluding_strongest": 0.1}
                    for k in ("spread", "spread_four", "peer")
                }
                for level in ev.LEVELS
            }
        },
        "exit_effect": {k: {"base": ev.paired_detail([], [])} for k in policy.EXTRA},
    }
    boundary = deepcopy(main)
    assert ev.checks(p, main, boundary) == []
    main["books"]["spread_guard"]["stress"]["without_best_week"] = None
    boundary["exit_paired"]["spread_guard"]["base"]["spread_four"][
        "excluding_strongest"
    ] = -1
    main["failed"] = ev.checks(p, main, boundary)
    assert set(main["failed"]) == {
        "main:stress:net_or_dd",
        "boundary:base:concentrated_vs_spread_four",
    }
    main["screen_passed"] = False
    other = {**main, "assets": ar.GROUPS["B"], "failed": [], "screen_passed": True}
    report_bytes = report.render(
        p,
        {"members": [{"steps": {"cpu": 1, "cuda": 0}}]},
        {"A": (main, boundary), "B": (other, boundary)},
    )
    text = report_bytes.decode()
    assert "未通过" in text and "A 组" in text and "B 组" in text
