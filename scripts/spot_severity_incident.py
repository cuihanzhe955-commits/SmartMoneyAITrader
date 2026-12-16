"""Explain one frozen UNI spot ticket from verified offline evidence."""

import json
from datetime import UTC, datetime, timedelta, timezone
from math import isclose
from pathlib import Path

import numpy as np

from scripts import spot_analogy as memory
from scripts import spot_model_store as store
from scripts import spot_tail_comparison as archive
from scripts import spot_tail_roles as roles

TIME = 1795449600000
MINUTE = 60_000
MONTH = "2026-11"
ASSET = "UNIUSDT"
COSTS = {"base": 0.0015, "stress": 0.003}
FEE = 0.001
BUDGET = 25.0
GATE = 0.25
MATCHED = ("old", "old_one", "roles", "roles_memory")
TAIL = ("tail", "tail_raw", "tail_no_guard")
check = store.require


def near(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-8)


def evidence():
    receipt = roles.data.read(roles.ROOT / "rechecked.json")
    path = roles.ROOT / "result.json"
    result_hash = store.digest(path)
    check(
        receipt["input_sha256"] == result_hash
        and receipt["selector_exact"] is True
        and receipt["reconciled"] is True,
        "role result does not match its offline recheck",
    )
    result = roles.data.read(path)
    hashes = result["evidence"]
    check(
        result["reconciled"] is True
        and result["execution"] == "none"
        and hashes["protocol"] == roles.LOCK
        and hashes["decision"] == roles.seal(),
        "role evaluation evidence drift",
    )
    for key, path in {
        "source": Path(roles.__file__).with_name("spot_tail_roles_eval.py"),
        "archives": roles.ROOT / "archives.json",
        "tickets": roles.ROOT / "tickets.jsonl",
        "forecasts": roles.ROOT / "forecasts.npz",
        "neighbors": roles.ROOT / "neighbors.npz",
    }.items():
        check(store.digest(path) == hashes[key], f"evidence hash mismatch: {key}")
    with (roles.ROOT / "tickets.jsonl").open(encoding="utf8") as stream:
        journal = [json.loads(line) for line in stream]
    matches = [t for t in journal if t["time"] == TIME and t["asset"] == ASSET]
    check(
        len(journal) == receipt["ticket_rows"]
        and tuple(t["arm"] for t in matches) == MATCHED,
        "unexpected matching ticket rows",
    )
    ticket = matches[-1]
    check(
        all({**t, "arm": ticket["arm"]} == ticket for t in matches),
        "matched ticket economics differ",
    )
    return receipt, result, ticket


def forecasts(assets):
    with np.load(roles.ROOT / "forecasts.npz", allow_pickle=False) as raw:
        t, eligible = raw["timestamp"], raw["eligible"]
        group = np.flatnonzero(t == TIME)
        check(
            len(group) == len(assets) == 8
            and group[0] % 8 == 0
            and np.array_equal(group, group[0] + np.arange(8)),
            "incident row does not match the frozen asset order",
        )
        uni = assets.index(ASSET)
        slot = int(np.searchsorted(np.flatnonzero(eligible), group[uni]))
        keys = [
            "eligible",
            "truth",
            "observed_adverse",
            "role_adjusted_bp",
            "role_mixed",
            "role_rate",
            "role_radius",
            "role_unfamiliar",
            "raw15_flag",
            "cal15_flag",
        ]
        for arm in MATCHED + TAIL:
            keys.extend(
                arm + "_" + field
                for field in ("flag", "pred", "net", "sd", "up", "loss")
            )
        for arm in TAIL:
            keys.extend(
                arm + "_" + field
                for field in ("extreme", "excess", "q90", "adverse", "downside")
            )
        return {key: raw[key][group].tolist() for key in keys}, t[eligible], slot


def neighbor_gate(row, times, slot, receipt):
    library, fitted = memory.ready()
    with np.load(roles.ROOT / "neighbors.npz", allow_pickle=False) as raw:
        clock, refs = raw["time"], raw["neighbor"][slot]
        distances = raw["distance"][slot]
        frequency, radius = float(raw["frequency"][slot]), float(raw["radius"][slot])
    check(
        len(clock) == receipt["individual_target_rows"]
        and np.array_equal(clock, times)
        and clock[slot] == TIME
        and refs.shape == distances.shape == (64,)
        and ((refs >= 0) & (refs < len(library["t"]))).all()
        and np.isfinite(distances).all()
        and (np.diff(distances) >= 0).all()
        and radius == distances[-1],
        "incident neighbor alignment differs",
    )
    stamps = library["t"][refs]
    check(
        (stamps + 241 * MINUTE < TIME).all()
        and len(set(stamps // memory.DAY)) == receipt["distinct_preceding_days"] == 64,
        "invalid neighbor day or future reference",
    )
    votes = int(np.count_nonzero(library["adverse"][refs] >= 300 - 1e-9))
    limit = fitted["radius"]
    mixed = 0.75 * row["tail_extreme"] + 0.25 * frequency
    check(
        frequency == votes / 64 == row["role_rate"]
        and radius == row["role_radius"]
        and near(mixed, row["role_mixed"])
        and (radius > limit) == row["role_unfamiliar"],
        "incident memory scoring mismatch",
    )
    return {
        "votes_at_least_300bp": votes,
        "distinct_prior_utc_days": 64,
        "vote_fraction": frequency,
        "mixed_probability": mixed,
        "mixed_pass": mixed < GATE,
        "radius": radius,
        "novelty_limit": limit,
        "novelty_pass": radius <= limit,
    }


def gross_bp(start, end):
    return 10_000 * (end / start - 1)


def cashflow(entry, exit_, slip):
    units = BUDGET / (entry * (1 + COSTS["base"]) * (1 + FEE))
    buy = units * entry * (1 + slip)
    sell = units * exit_ * (1 - slip)
    spent = buy * (1 + FEE)
    return {
        "spent": spent,
        "gross": units * (exit_ - entry),
        "fees": (buy + sell) * FEE,
        "slippage": units * (entry + exit_) * slip,
        "net": sell * (1 - FEE) - spent,
    }


def price_path(closes, index):
    before = float(closes[index - 1])
    path = closes[index : index + 241]
    entry = float(path[0])
    milestones = {
        "entry": 0,
        "after_15m": 15,
        "after_30m": 30,
        "after_1h": 60,
        "after_2h": 120,
        "after_3h": 180,
        "exit": 240,
        "lowest_close": int(path.argmin()),
        "highest_close": int(path.argmax()),
    }
    return {
        "predecision_close": before,
        "predecision_4h_bp": gross_bp(float(closes[index - 241]), before),
        "predecision_24h_bp": gross_bp(float(closes[index - 1441]), before),
        "postentry": {
            name: {
                "ms": TIME + (elapsed + 1) * MINUTE,
                "elapsed_minutes": elapsed,
                "close": float(path[elapsed]),
                "signed_bp": gross_bp(entry, float(path[elapsed])),
            }
            for name, elapsed in milestones.items()
        },
    }


def run():
    plan = roles.plan()
    files = roles.inventory(plan)
    receipt, result, ticket = evidence()
    check(len(files) == receipt["archive_count"], "inventory count differs")
    assets = plan["assets"]
    panel, times, slot = forecasts(assets)
    row = {key: values[assets.index(ASSET)] for key, values in panel.items()}
    break_even = (
        1 / ((1 - FEE) * (1 - COSTS["base"]) / ((1 + FEE) * (1 + COSTS["base"]))) - 1
    ) * 10_000
    old_floor = row["old_pred"] - row["old_sd"]
    legacy = [
        eligible and pred - sd > break_even and up > 0.5
        for eligible, pred, sd, up in zip(
            panel["eligible"],
            panel["old_pred"],
            panel["old_sd"],
            panel["old_up"],
            strict=True,
        )
    ]
    selected = [symbol for symbol, flag in zip(assets, legacy, strict=True) if flag]
    risk_charge = 12.5 * row["tail_loss"] + 0.05 * row["tail_excess"]
    margin = row["old_net"] - risk_charge
    gate = neighbor_gate(row, times, slot, receipt)
    check(
        legacy == panel["old_flag"]
        and selected == [ASSET]
        and all(panel[arm + "_flag"] == legacy for arm in MATCHED)
        and row["old_net"] > 0
        and margin > 0
        and near(margin, row["role_adjusted_bp"])
        and row["tail_extreme"] < GATE
        and gate["mixed_pass"]
        and gate["novelty_pass"]
        and all(row[arm + "_pred"] == ticket["predicted_bp"] for arm in MATCHED)
        and all(row[arm + "_net"] == ticket["predicted_net_bp"] for arm in MATCHED),
        "incident did not pass the recorded gates",
    )
    independent_margin = row["tail_net"] - risk_charge
    check(
        independent_margin <= 0
        and not row["tail_flag"]
        and row["tail_net"] - 12.5 * row["tail_loss"] <= 0
        and not row["tail_no_guard_flag"],
        "unexpected independent model decision",
    )
    index = (TIME - roles.data.arch.rd.start(MONTH)) // MINUTE
    paths, archive_hashes = {}, {}
    for symbol in ("BTCUSDT", "ETHUSDT", ASSET):
        url = roles.data.arch.ds.archive.archive_url(symbol, MONTH)
        paths[symbol] = price_path(archive.prices(files, symbol, MONTH), index)
        archive_hashes[symbol] = files[url][1]["sha256"]
    marks = paths[ASSET]["postentry"]
    entry, exit_ = marks["entry"]["close"], marks["exit"]["close"]
    realized, adverse = marks["exit"]["signed_bp"], -marks["lowest_close"]["signed_bp"]
    check(
        (ticket["entry"], ticket["exit"]) == (entry, exit_)
        and (ticket["entry_ms"], ticket["exit_ms"])
        == (marks["entry"]["ms"], marks["exit"]["ms"])
        and near(realized, ticket["realized_bp"])
        and near(realized, row["truth"])
        and near(adverse, row["observed_adverse"]),
        "archive path differs from the recorded ticket",
    )
    cash = {level: cashflow(entry, exit_, slip) for level, slip in COSTS.items()}
    for level, values in cash.items():
        check(
            all(
                near(value, ticket["cashflows"][level][key])
                for key, value in values.items()
            )
            and near(
                values["gross"] - values["fees"] - values["slippage"], values["net"]
            ),
            f"incident cashflows differ at {level}",
        )

    when = datetime.fromtimestamp(TIME / 1000, UTC)
    return {
        "decision_ms": TIME,
        "decision_utc": when.isoformat(),
        "decision_beijing": when.astimezone(timezone(timedelta(hours=8))).isoformat(),
        "ticket": ticket,
        "matched_ticket_arms": list(MATCHED),
        "original_flagged_assets": selected,
        "legacy": {
            "predicted_gross_bp": row["old_pred"],
            "predicted_net_bp": row["old_net"],
            "sd_bp": row["old_sd"],
            "gross_less_sd_bp": old_floor,
            "gross_break_even_bp_strict": break_even,
            "p_up": row["old_up"],
            "p_up_floor_strict": 0.5,
        },
        "role_guard": {
            "minimum_margin_bp_strict": 0,
            "margin_bp": margin,
            "risk_charge_bp": risk_charge,
            "dip_probability_50bp": row["tail_loss"],
            "expected_excess_bp": row["tail_excess"],
            "p_adverse_at_least_300bp": row["tail_extreme"],
            "probability_cap_strict": GATE,
            "unmixed_pass": row["tail_extreme"] < GATE,
            **gate,
        },
        "independent_tail": {
            "predicted_gross_bp": row["tail_pred"],
            "predicted_net_bp": row["tail_net"],
            "own_guard_margin_bp": independent_margin,
            "p_up": row["tail_up"],
            "adverse_point_bp": row["tail_adverse"],
            "adverse_q90_bp": row["tail_q90"],
            "direction_and_own_return_used_by_roles": False,
            "q90_used_by_roles": False,
            "flags": {arm: row[arm + "_flag"] for arm in TAIL + ("raw15", "cal15")},
        },
        "realized": {
            "gross_bp": realized,
            "adverse_close_bp": adverse,
            "adverse_event_at_least_300bp": adverse >= 300,
            "adverse_under_predicted_q90": adverse <= row["tail_q90"],
            "gross_forecast_minus_realized_bp": row["old_pred"] - realized,
            "base_net_bp_of_ticket_budget": cash["base"]["net"] / BUDGET * 10_000,
            "base_net_forecast_minus_realized_bp": row["old_net"]
            - cash["base"]["net"] / BUDGET * 10_000,
            "cashflows_usdt": cash,
            "funding_usdt": 0,
        },
        "time_convention": "Bar close indexed by the next minute boundary. Postentry marks are signed from entry.",
        "market_paths": paths,
        "source": {
            "result_sha256": receipt["input_sha256"],
            "bound_inputs": result["evidence"],
            "november_spot_archive_sha256": archive_hashes,
            "verified_archive_count": len(files),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
