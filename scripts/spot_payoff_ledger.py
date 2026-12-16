"""Reconstruct the offline payoff decisions and independently settle their books."""

import numpy as np

from scripts import spot_severity_ledger as severity
from scripts import spot_tail_comparison as comparison

ARMS = (*severity.ARMS, "payoff")
PROBABILITIES = (
    "payoff_loss",
    "tail_loss",
    "tail_extreme",
    "role_mixed",
    "fresh_extreme",
    "payoff_extreme",
)
check = severity.check


def _payoff_mask(v, shape):
    row_shape = (shape[0] * shape[1],)
    flags = {}
    for key in ("eligible", "role_unfamiliar", "payoff_flag"):
        row = np.asarray(v[key])
        check(row.shape == row_shape and row.dtype == bool, f"invalid {key}")
        flags[key] = row.reshape(shape)
    eligible = np.ones(shape, dtype=bool)
    eligible[:, [2, 4]] = False
    check(np.array_equal(flags["eligible"], eligible), "invalid context eligibility")

    values = {}
    for key in (
        "payoff_pred",
        "payoff_net",
        "payoff_margin",
        "payoff_excess",
        "tail_excess",
        *PROBABILITIES,
    ):
        row = np.asarray(v[key])
        check(
            row.shape == row_shape and row.dtype.kind == "f" and np.isfinite(row).all(),
            f"invalid {key}",
        )
        values[key] = row.reshape(shape)
    for key in PROBABILITIES:
        check(((values[key] >= 0) & (values[key] <= 1)).all(), f"invalid {key} range")
    for key in ("payoff_excess", "tail_excess"):
        check((values[key] >= 0).all(), f"invalid {key} range")

    fee, slip = 0.001, 0.0015
    buy = (1 + slip) * (1 + fee)
    sell = (1 - slip) * (1 - fee)
    net = (values["payoff_pred"] * (1 - slip) * (1 - fee) + 1e4 * (sell - buy)) / buy
    margin = (
        net
        - 12.5 * np.maximum(values["payoff_loss"], values["tail_loss"])
        - 0.05 * np.maximum(values["payoff_excess"], values["tail_excess"])
    )
    for key, rebuilt in (("payoff_net", net), ("payoff_margin", margin)):
        check(
            np.allclose(values[key], rebuilt, rtol=0, atol=1e-8),
            f"{key} differs from independent calculation",
        )

    allowed = eligible & ~flags["role_unfamiliar"]
    for key in ("tail_extreme", "role_mixed", "fresh_extreme", "payoff_extreme"):
        allowed &= values[key] < 0.25
    ranked = np.where(allowed, margin, -np.inf)
    rows = np.arange(len(ranked))
    first_max = ranked.argmax(axis=1)
    rebuilt = np.zeros(shape, dtype=bool)
    rebuilt[rows, first_max] = ranked[rows, first_max] > 0
    check(
        np.array_equal(flags["payoff_flag"], rebuilt),
        "payoff_flag differs from independent selection",
    )
    return rebuilt


def reconcile(p, files, v, totals):
    """Audit forecasts against closed-minute paths and the evaluator's signal books."""
    from scripts.spot_payoff_archives import independent_paths

    assets = p["assets"]
    check(
        len(assets) == len(set(assets)) == 8
        and (assets[2], assets[4]) == ("BTCUSDT", "ETHUSDT"),
        "invalid payoff asset ordering",
    )
    check(tuple(p["arms"]) == ARMS and set(totals) == set(ARMS), "invalid payoff arms")
    check(
        (comparison.CAPITAL, comparison.BUDGET) == (400, 25)
        and comparison.LEVELS == {"base": 0.0015, "stress": 0.003},
        "frozen payoff costs differ",
    )
    check(bool(p["months"]), "empty payoff observation window")
    months = [independent_paths(p, files, month) for month in p["months"]]
    stamps = np.concatenate([clock for clock, _ in months])
    paths = np.concatenate([path for _, path in months])
    check(
        stamps.dtype == np.int64
        and stamps.ndim == 1
        and stamps.size > 0
        and paths.shape == (len(stamps), 241, 8)
        and np.isfinite(paths).all()
        and (paths > 0).all(),
        "invalid independent payoff grid",
    )
    masks = severity._masks(v, stamps, paths)
    masks["payoff"] = _payoff_mask(v, (len(stamps), 8))

    books, changes = {arm: {} for arm in ARMS}, {}
    for level, slip in comparison.LEVELS.items():
        gains = {}
        for arm, mask in masks.items():
            book, pnl = comparison.ledger(stamps, paths, mask, slip)
            severity._weekly(
                stamps,
                paths,
                mask,
                slip,
                book,
                pnl,
                totals[arm]["books"]["signal"][level],
            )
            books[arm][level], gains[arm] = book, pnl
        changes[level] = {
            "roles_memory_to_payoff": comparison.paired(
                masks["roles_memory"],
                masks["payoff"],
                gains["roles_memory"],
                gains["payoff"],
            )
        }
    comparison.cross_check(books, totals)
    return {
        "books": books,
        "timestamps": stamps.tolist(),
        "reconciled": True,
        "comparison": changes,
    }
