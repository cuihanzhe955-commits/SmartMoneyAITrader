"""Replay the frozen spot controls from closed public minute matrices."""

import json
from dataclasses import dataclass

import numpy as np

from scripts import spot_analogy as memory
from scripts import spot_edge_model as universe
from scripts import spot_flow_archives as flow
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as legacy
from scripts import spot_regime_archives as regime
from scripts import spot_regime_data as history
from scripts import spot_regime_run as regime_run
from scripts import spot_regime_train as regime_model
from scripts import spot_severity_incident as incident
from scripts import spot_tail_eval as tail
from scripts import spot_tail_roles as roles
from scripts import spot_tail_roles_eval as role_eval

MINUTE = history.MINUTE
WIDTH = 8
check = store.require


@dataclass(frozen=True)
class _State:
    legacy_models: tuple
    tail_models: tuple
    norm: dict
    calibration: tuple
    library: dict
    radius: float


def _legacy_models():
    p = regime.plan()
    path = store.safe_path(regime_model.ROOT / "models/model.json")
    check(store.digest(path) == flow.plan()["control"], "legacy model digest differs")
    spec = roles.data.read(path)
    check(
        spec["protocol"] == regime.LOCK
        and spec["source"] == store.digest(regime_model.__file__)
        and spec["receipt"] == regime_run.RECEIPT
        and spec["training"] == p["fit"]
        and spec["calibration"] == p["calibration"],
        "legacy model vintage differs",
    )
    return tuple(
        regime_model.load_role(
            path.parent / "legacy", spec["members"]["legacy"], p["legacy"]
        )
    )


def build(torch):
    """Load the original checked weights, calibration and historical library once."""
    roles.plan()
    _, spec = tail.fit.validated()
    primary = spec["members"][:3]
    models = tail.load_models(torch, {**spec, "members": primary})
    library, fitted = memory.ready()
    return _State(
        _legacy_models(),
        tuple(models),
        spec["data"]["norm"],
        tuple(spec["calibration"]["groups"]),
        library,
        fitted["radius"],
    )


def forecast(torch, state, bars, tape, idx, *, origin_ms):
    """Return one row per decision and asset in the frozen eight-column order.

    ``origin_ms`` is the true UTC open of row zero. Index ``idx`` is the
    last closed bar, so its decision time is ``origin_ms + (idx + 1) * 60000``.
    Tape columns are quote volume, taker-buy quote volume, and trade count.
    """
    idx = tail.d.pf._indices(bars, idx)
    check(
        isinstance(origin_ms, (int, np.integer))
        and 0 < origin_ms <= np.iinfo(np.int64).max - (int(idx[-1]) + 1) * MINUTE
        and origin_ms % MINUTE == 0,
        "invalid UTC minute origin",
    )
    x, scale = tail.d.causal(bars, tape, idx, state.norm)
    old_x, old_scale = history.past_features(bars, idx)
    history.verify_past(bars, idx, old_x, old_scale, False)
    old = legacy.legacy_forecast(state.legacy_models, old_x, old_scale)
    raw_tail = tail.fit.forecast(torch, state.tail_models, x, scale)
    adjusted = tail.m.adjust(raw_tail, scale, state.calibration)
    eligible = universe.investible(len(x))
    values = {"eligible": eligible, "vol_scale": scale}
    values.update({"old_" + key: array for key, array in old.items()})
    values["old_flag"] = values["old_flag"] & eligible
    tail.m.attach(values, "tail", adjusted)

    values["timestamp"] = (int(origin_ms) + (idx + 1) * MINUTE).repeat(WIDTH)
    when = values["timestamp"][eligible]
    neighbors = memory.query(state.library, x[eligible, 0, 6:], when)
    role_eval.add_decisions(values, when, neighbors, state.radius)
    del values["timestamp"]
    return values


def _compare(values, reference, scope):
    errors = {}
    for key, got in values.items():
        expected = reference[key]
        check(
            got.shape == expected.shape and got.dtype == expected.dtype,
            f"{scope}: shape or dtype for {key}",
        )
        if got.dtype.kind != "f" or key == "role_rate":
            check(np.array_equal(got, expected), f"{scope}: exact mismatch for {key}")
            continue
        # CPU tensor batching can round the same logits slightly differently.
        # Use tighter tolerances for probabilities and retrieval distances.
        if key == "role_radius":
            atol, rtol = 1e-10, 0.0
        elif key.rsplit("_", 1)[-1] in {
            "up",
            "loss",
            "win",
            "extreme",
            "crash",
            "mixed",
        }:
            atol, rtol = 2e-6, 0.0
        else:
            atol, rtol = 5e-4, 2e-6
        delta = float(np.max(np.abs(got - expected)))
        check(
            np.allclose(got, expected, rtol=rtol, atol=atol),
            f"{scope}: {key} differs by up to {delta:g}",
        )
        errors[key] = delta
    return errors


def _selected_tickets(values, stamps, p, journal):
    matched = {}
    for arm in (a for a in p["arms"] if a + "_flag" in values):
        recorded = [row for row in journal if row["arm"] == arm]
        rows = np.flatnonzero(values[arm + "_flag"])
        identity = [(int(stamps[i]), p["assets"][i % WIDTH]) for i in rows]
        check(
            identity == [(r["time"], r["asset"]) for r in recorded],
            f"ticket mismatch for {arm}",
        )
        if recorded:
            _compare(
                {key: values[arm + "_" + key][rows] for key in ("pred", "net")},
                {
                    "pred": np.array([r["predicted_bp"] for r in recorded]),
                    "net": np.array([r["predicted_net_bp"] for r in recorded]),
                },
                f"{arm} tickets",
            )
        matched[arm] = len(rows)
    return matched


def parity(torch, state):
    """Verify all modeled rows against the sealed October/November role replay."""
    p = roles.plan()
    files = roles.inventory(p)
    receipt, recorded, _ = incident.evidence()
    check(
        p["holdout"] == ["2026-10", "2026-11"]
        and len(files) == receipt["archive_count"],
        "unexpected parity coverage",
    )
    with np.load(roles.ROOT / "forecasts.npz", allow_pickle=False) as frozen:
        stamps = frozen["timestamp"]
        batches, months, offset = [], {}, 0
        for month in p["holdout"]:
            pairs = [tail.confirm.read(files, asset, month) for asset in p["assets"]]
            bars, tape = (np.stack(group, axis=1) for group in zip(*pairs, strict=True))
            idx = np.arange(1679, len(bars) - 241, 240)
            origin = history.start(month)
            values = forecast(torch, state, bars, tape, idx, origin_ms=origin)
            end = offset + len(idx) * WIDTH
            rows = slice(offset, end)
            month_stamps = (origin + (idx + 1) * MINUTE).repeat(WIDTH)
            check(
                np.array_equal(month_stamps, stamps[rows]),
                f"{month}: timestamps differ",
            )
            errors = _compare(values, {key: frozen[key][rows] for key in values}, month)
            prefix_checks = []
            for j in (0, len(idx) // 2, len(idx) - 1):
                cutoff = idx[j] + 1
                cut = forecast(
                    torch,
                    state,
                    bars[:cutoff],
                    tape[:cutoff],
                    idx[j : j + 1],
                    origin_ms=origin,
                )
                panel = slice(j * WIDTH, (j + 1) * WIDTH)
                delta = _compare(
                    cut,
                    {key: array[panel] for key, array in values.items()},
                    f"{month} prefix {j}",
                )
                prefix_checks.append(
                    {
                        "decision_ms": int(month_stamps[j * WIDTH]),
                        "max_abs_error": max(delta.values()),
                    }
                )
            months[month] = {
                "decision_times": len(idx),
                "rows": len(month_stamps),
                "eligible": int(values["eligible"].sum()),
                "exact_fields": sorted(set(values) - errors.keys()),
                "max_abs_error_by_field": errors,
                "prefix_checks": prefix_checks,
            }
            batches.append(values)
            offset = end

        check(
            offset == len(stamps) == WIDTH * receipt["decision_times"] == WIDTH * 350,
            "incomplete parity",
        )
        pooled = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
        source = {
            key: frozen[key]
            for key in (
                "timestamp",
                "truth",
                *(arm + "_" + field for arm in p["arms"] for field in ("flag", "net")),
            )
        }

    with np.load(roles.ROOT / "neighbors.npz", allow_pickle=False) as frozen:
        at = stamps[pooled["eligible"]]
        indices = frozen["neighbor"]
        check(
            np.array_equal(frozen["time"], at)
            and indices.shape == (len(at), memory.K)
            and ((indices >= 0) & (indices < len(state.library["t"]))).all(),
            "sealed neighbor alignment differs",
        )
        dates = state.library["t"][indices]
        rates = (state.library["adverse"][indices] >= 300 - 1e-9).mean(axis=1)
        check(
            np.all(dates + 241 * MINUTE < at[:, None])
            and np.all(np.diff(np.sort(dates // memory.DAY, axis=1), axis=1) > 0)
            and np.array_equal(rates, frozen["frequency"])
            and np.array_equal(rates, pooled["role_rate"][pooled["eligible"]]),
            "nearest rates or chronology differ",
        )

    with (roles.ROOT / "tickets.jsonl").open(encoding="utf-8") as stream:
        journal = [json.loads(line) for line in stream]
    audit = tail.audit.verify_tickets(recorded, source, journal, p)
    check(
        store.encode(audit) == store.encode(recorded["audit"]),
        "original ticket audit differs",
    )
    return {
        "decision_times": receipt["decision_times"],
        "rows": len(stamps),
        "months": months,
        "nearest_rates_exact": len(at),
        "original_tickets_reconciled": len(journal),
        "matched_control_tickets": _selected_tickets(pooled, stamps, p, journal),
        "result_sha256": receipt["input_sha256"],
        "forecast_sha256": recorded["evidence"]["forecasts"],
        "ticket_sha256": recorded["evidence"]["tickets"],
    }
