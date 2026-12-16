"""Reconstruct the severity panel's offline spot books from raw minutes."""

import calendar
from datetime import UTC, date, datetime
from zipfile import ZipFile

import numpy as np

from scripts import spot_model_store as store
from scripts import spot_severity_archives as archives
from scripts import spot_shadow_horizon_score as pricing
from scripts import spot_tail_comparison as comparison

ARMS = ("old", "old_one", "roles_memory", "joint")
OBSERVATION_START = 1679
HOLD_MINUTES = 240
MINUTE_MS = 60_000
MINUTE_US = 60_000_000
TOL = 1e-7
check = store.require


def _start(period):
    day = date.fromisoformat(period if len(period) == 10 else period + "-01")
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def _timestamp(field):
    check(len(field) == 16 and field.isdigit(), "invalid microsecond timestamp text")
    return int(field)


def _minute_closes(file, stem, period):
    """Read only the open time, close price and close time of each official minute."""
    n = (
        1440
        if len(period) == 10
        else calendar.monthrange(*map(int, period.split("-")))[1] * 1440
    )
    with ZipFile(file) as zipped:
        members = zipped.infolist()
        check(
            len(members) == 1
            and members[0].filename == stem + ".csv"
            and 0 < members[0].file_size <= 18_000_000,
            f"unexpected closing-price ZIP member: {stem}",
        )
        with zipped.open(members[0]) as rows:
            columns = np.loadtxt(
                rows,
                delimiter=",",
                comments=None,
                ndmin=2,
                usecols=(0, 4, 6),
                converters={0: _timestamp, 6: _timestamp},
            )
    opens = _start(period) * 1_000_000 + MINUTE_US * np.arange(n, dtype=np.int64)
    check(
        columns.shape == (n, 3)
        and np.array_equal(columns[:, 0], opens)
        and np.array_equal(columns[:, 2], opens + MINUTE_US - 1),
        f"minute clock mismatch: {stem}",
    )
    check(
        np.isfinite(columns[:, 1]).all() and (columns[:, 1] > 0).all(),
        f"unusable closing price: {stem}",
    )
    return columns[:, 1]


def _month_paths(closes, month):
    # idx is the last completed bar available. Entry prices are close[idx + 1].
    idx = np.arange(OBSERVATION_START, len(closes) - HOLD_MINUTES - 1, HOLD_MINUTES)
    check(
        len(idx) > 0 and closes.shape[1:] == (8,),
        f"empty or invalid panel grid: {month}",
    )
    clock = _start(month) * 1000 + (idx + 1) * MINUTE_MS
    path = closes[idx[:, None] + np.arange(1, HOLD_MINUTES + 2)]
    return clock, path


def _paths(p, panel, files):
    expected = archives.sources(p, panel)
    check(
        files.keys() == expected.keys(),
        f"incomplete or foreign archive inventory: {panel}",
    )
    cohort = p["panels"][panel]
    clocks, paths = [], []
    for month in cohort["months"]:
        periods = [day for day in cohort["daily"] if day.startswith(month + "-")] or [
            month
        ]
        parsed = []
        for symbol in cohort["assets"]:
            parts = []
            for period in periods:
                url = archives._url(symbol, period)
                path, row = files[url]
                path = store.safe_path(path)
                check(
                    path == store.safe_path(expected[url]),
                    f"closing-price source moved: {url}",
                )
                archives.arch._verify(path, row, url)
                parts.append(_minute_closes(path, path.stem, period))
            parsed.append(np.concatenate(parts))
        stamps, path = _month_paths(np.column_stack(parsed), month)
        clocks.append(stamps)
        paths.append(path)
    return np.concatenate(clocks), np.concatenate(paths)


def _masks(v, stamps, paths):
    clock = np.asarray(v["timestamp"])
    check(
        clock.dtype == np.int64 and np.array_equal(clock, stamps.repeat(8)),
        "decision clock differs from rebuilt minute paths",
    )
    opening = paths[:, 0]
    expected = {
        "truth": 1e4 * (paths[:, -1] / opening - 1),
        "observed_adverse": 1e4 * (1 - paths.min(axis=1) / opening),
    }
    for key, rebuilt in expected.items():
        actual = np.asarray(v[key])
        check(
            actual.shape == clock.shape
            and actual.dtype.kind == "f"
            and np.allclose(actual, rebuilt.ravel(), rtol=0, atol=1e-8),
            f"{key} differs from rebuilt minute paths",
        )
        if key == "observed_adverse":
            check((actual >= 0).all(), "negative adverse path magnitude")

    masks = {}
    for arm in ARMS:
        flag = np.asarray(v[arm + "_flag"])
        check(flag.dtype == bool and flag.shape == clock.shape, f"invalid {arm} flags")
        flags = flag.reshape(-1, 8)
        check(not flags[:, [2, 4]].any(), f"context trading in {arm}")
        if arm != "old":
            check((flags.sum(axis=1) <= 1).all(), f"multiple tickets per slot in {arm}")
        masks[arm] = flags
    for left, right in (
        ("old", "old_one"),
        ("old", "roles_memory"),
        ("roles_memory", "joint"),
    ):
        check(
            not (masks[right] & ~masks[left]).any(),
            f"{right} added a ticket outside {left}",
        )
    return masks


def _weekly(stamps, paths, mask, slip, book, pnl, reference):
    weeks = [comparison.week(stamp) for stamp in stamps]
    weekly = {}
    for index in np.flatnonzero(mask.any(axis=1)):
        week = weeks[index]
        weekly[week] = weekly.get(week, 0.0) + float(pnl[index].sum())
    check(
        weekly.keys() == reference["weekly"].keys()
        and all(
            abs(value - reference["weekly"][week]) < TOL
            for week, value in weekly.items()
        ),
        "weekly PnL does not reconcile",
    )
    best = reference["best_week"]
    if weekly:
        check(
            best in weekly and abs(weekly[best] - max(weekly.values())) < TOL,
            "wrong best week",
        )
    else:
        check(best is None, "empty book has a best week")
    book["best_week"] = best
    book["weekly"] = weekly
    book["excluded_best_week"] = None
    if len(weekly) > 1:
        retained = mask & (np.asarray(weeks) != best)[:, None]
        excluded, _ = comparison.ledger(stamps, paths, retained, slip)
        check(
            abs(excluded["net"] - book["without_best_week"]) < TOL,
            "best-week removal mismatch",
        )
        book["excluded_best_week"] = {
            "removed_week": best,
            "net": excluded["net"],
            "drawdown_pct": excluded["drawdown_pct"],
            "tickets": excluded["tickets"],
        }
    else:
        check(
            book["without_best_week"] is None,
            "insufficient weeks reported as a sensitivity",
        )

    trough = book["trough"]
    if trough:
        check(
            abs((1 - trough["to"] / trough["from"]) * 100 - book["drawdown_pct"]) < TOL
            and (trough["from_ms"] is None or trough["from_ms"] <= trough["to_ms"]),
            "peak-to-trough drawdown does not reconcile",
        )
    else:
        check(book["drawdown_pct"] == 0, "drawdown with no trough")


def _books(stamps, paths, masks, totals):
    check(set(totals) == set(ARMS), "unexpected score-arm totals")
    books, changes = {arm: {} for arm in ARMS}, {}
    for level, slip in comparison.LEVELS.items():
        gains = {}
        for arm in ARMS:
            book, pnl = comparison.ledger(stamps, paths, masks[arm], slip)
            _weekly(
                stamps,
                paths,
                masks[arm],
                slip,
                book,
                pnl,
                totals[arm]["books"]["signal"][level],
            )
            books[arm][level], gains[arm] = book, pnl
        changes[level] = {
            left + "_to_" + right: comparison.paired(
                masks[left], masks[right], gains[left], gains[right]
            )
            for left, right in (
                ("old", "old_one"),
                ("old", "roles_memory"),
                ("old_one", "roles_memory"),
                ("roles_memory", "joint"),
            )
        }
    comparison.cross_check(books, totals)
    return books, changes


def reconcile(p, panel, files, v, totals):
    """Return an independent evidence record for one complete panel."""
    check(panel in archives.PANELS, "unknown severity ledger panel")
    check(tuple(p["arms"]) == ARMS, "unexpected severity ledger arms")
    check(
        p["costs"]
        == {
            "capital": comparison.CAPITAL,
            "ticket": comparison.BUDGET,
            "fee_bps_each": 10,
            "slip_bps_each": 15,
            "stress_slip_bps_each": 30,
        }
        and (pricing.CAPITAL, pricing.TICKET, pricing.FEE, pricing.SLIP)
        == (400, 25, 0.001, 0.0015)
        and comparison.LEVELS == {"base": 0.0015, "stress": 0.003},
        "frozen severity cost assumptions differ",
    )
    stamps, paths = _paths(p, panel, files)
    masks = _masks(v, stamps, paths)
    books, changes = _books(stamps, paths, masks, totals)
    return {
        "panel": panel,
        "reconciled": True,
        "archive_count": len(files),
        "timestamps": stamps.tolist(),
        "decision_count": len(stamps),
        "joint_proper_subset_of_roles_memory": bool(
            (masks["roles_memory"] & ~masks["joint"]).any()
        ),
        "books": books,
        "changes": changes,
    }
