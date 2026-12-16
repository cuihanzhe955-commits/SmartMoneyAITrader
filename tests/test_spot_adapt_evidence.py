"""Acceptance checks for matched-ticket attribution and the offline study boundary."""

import pytest

from scripts import spot_adapt_archives as archive
from scripts import spot_adapt_eval as ev
from scripts import spot_adapt_policy as policy
from scripts import spot_adapt_run as job


def ticket(t, net):
    return {
        "time": t,
        "asset": archive.TARGETS[0],
        "index": 0,
        "entry_ms": t,
        "exit_ms": t + 43_200_000,
        "units": 1.0,
        "spent": 25.0,
        "net": net,
        "gross": net + 0.13,
        "fee": 0.05,
        "slip": 0.08,
    }


def test_paired_cost_accounting_and_empty_sample():
    rows = [ticket(i * 43_200_000, v) for i, v in enumerate((1.0, -2.0, 0.5, 0.0))]
    kept = [rows[2].copy()]
    z = ev.breakdown(rows, kept)
    assert z["retained"] == 0.25 and z["skipped"] == 3 and z["would_win"] == 1
    assert z["would_net"] == -1 and z["profit_missed"] == 1 and z["loss_avoided"] == 2
    assert z["cost_saved"] == pytest.approx(0.39)
    assert [r["net"] for r in z["blocked"]] == [1.0, -2.0, 0.0]
    assert ev.breakdown([], [])["retained"] is None
    assert ev.breakdown(rows, rows)["blocked"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"time": 1},
        {"asset": "BTCUSDT"},
        {"index": 5},
        {"entry_ms": 2},
        {"exit_ms": 3},
        {"units": 2.0},
        {"spent": 26.0},
        {"fee": 0.0},
        {"slip": 0.0},
        {"net": 1.0},
        {"gross": 0.0},
    ],
)
def test_veto_cannot_change_an_entry_or_reprice_it(change):
    row = ticket(0, 0.5)
    with pytest.raises(ValueError):
        ev.breakdown([row], [{**row, **change}])


def test_reject_duplicate_or_invented_trade():
    rows = [ticket(0, 1.0)]
    for before, after in ((rows * 2, rows), (rows, rows * 2), ([], rows)):
        with pytest.raises(ValueError, match="unexpected ticket"):
            ev.breakdown(before, after)


def test_new_assets_are_not_background_and_bad_panel_is_refused():
    assert (
        tuple(archive.ASSETS[int(i)] for i in policy.fixed.TARGETS) == archive.TARGETS
    )
    assert len(set(archive.TARGETS)) == 6
    assert not {"BTCUSDT", "ETHUSDT"}.intersection(archive.TARGETS)
    p = {"months": archive.MONTHS, "assets": archive.ASSETS, "targets": archive.TARGETS}
    urls = archive.sources(p)
    assert len(urls) == 112
    assert all(url.startswith("https://data.binance.vision/") for url in urls)
    assert sum(path.parent == archive.ROOT / "public" for path in urls.values()) == 84
    for key in p:
        with pytest.raises(ValueError, match="archive cohort"):
            archive.sources({**p, key: p[key][::-1]})


def test_network_is_only_for_monthly_archives():
    assert [row[0] for row in job.STAGES] == [
        "train",
        "monthly-history",
        "monthly-verification",
    ]
    for stage, module, action, _ in job.STAGES:
        command = job.command(stage, module, action)
        assert ("addaudithook(_offline)" in command) == (stage != "monthly-history")
        assert "_worker(False)" in command and f"spot_adapt_{module}" in command
    with pytest.raises(ValueError, match="undeclared"):
        job.command("monthly-history", "fit", "run()")


def test_a_single_profit_week_or_empty_boundary_cannot_pass_acceptance():
    p = {"primary": "adapt", "comparison": "relay", "controls": list(policy.NAMES[:-1])}

    def sample():
        books = {
            key: {
                level: {
                    "tickets": 40 if key == "adapt" else 35,
                    "net": 4.0 if key == "adapt" else 1.0,
                    "drawdown_pct": 1.5,
                    "without_best_week": 1.2,
                    "weekly": {n: 1.0 for n in range(12)},
                }
                for level in ev.LEVELS
            }
            for key in policy.NAMES
        }
        return {
            "entry_forecast": {
                "relay": {"direction": 0.6, "mae_bp": 50},
                "router": {"direction": 0.51, "mae_bp": 60},
            },
            "books": books,
            "months": {"synthetic": books},
            "filtered": {"adapt": {level: {"retained": 0.8} for level in ev.LEVELS}},
            "paired": {
                level: {
                    other: {"gain": 3.0, "excluding_strongest": 0.25}
                    for other in ("peer", "relay", "quality", "relative")
                }
                for level in ev.LEVELS
            },
        }

    main, extra = sample(), sample()
    assert not ev.checks(p, main, extra)
    main["books"]["adapt"]["base"]["without_best_week"] = 0.0
    extra["books"]["adapt"]["stress"]["without_best_week"] = None
    extra["filtered"]["adapt"]["stress"]["retained"] = None
    main["paired"]["stress"]["relative"]["excluding_strongest"] = -0.01
    assert set(ev.checks(p, main, extra)) == {
        "main:base:net_or_dd",
        "boundary:stress:net_or_dd",
        "boundary:stress:overfilter",
        "main:stress:concentrated_vs_relative",
    }
