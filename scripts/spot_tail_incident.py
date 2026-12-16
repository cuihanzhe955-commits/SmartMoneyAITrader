"""Reproduce confirmation row 1887 offline. Run from the project root with python -m scripts.spot_tail_incident."""

import json
from datetime import UTC, datetime, timedelta, timezone

import numpy as np

from scripts import spot_calibrated_archives as archive
from scripts import spot_calibrated_confirmation as confirmation
from scripts import spot_calibrated_inputs as cfg
from scripts import spot_calibrated_model as model
from scripts import spot_calibrated_train as train
from scripts import spot_calibrated_verify as audit
from scripts import spot_model_store as store
from scripts import spot_netprofit_train as cost
from scripts import spot_patch_features as features
from scripts import spot_patch_model as patch

ROW = 1887
TIME = 1770825600000
MINUTE = 60_000
MONTH = "2026-02"
RESULT_SHA = "f83b79d0adc5f86d092f641f59874490db74a0bf7d07920a8589c9f7762cfe3b"
CPU_BP_ATOL = 0.002
CPU_PROBABILITY_ATOL = 0.00002
ARMS = ("raw15", "cal15", "old")
check = store.require


def read_json(path):
    return json.loads(store.safe_path(path).read_bytes())


def time_record(ms):
    utc = datetime.fromtimestamp(ms / 1000, tz=UTC)
    china = timezone(timedelta(hours=8))
    return {
        "ms": ms,
        "utc": utc.isoformat(),
        "china": utc.astimezone(china).isoformat(),
    }


def archives(protocol, manifest):
    remote, _ = archive.sources(protocol)
    pinned = {r["url"]: r for r in read_json(manifest)["files"]}
    bars, tapes, evidence = [], [], {}
    for symbol in protocol["assets"]:
        url = cfg.old.ds.archive.archive_url(symbol, MONTH)
        path = confirmation.path_for(url, remote)
        info = pinned[url]
        # read() verifies the archive against both the sealed manifest and its checksum sidecar.
        close, tape = confirmation.read({url: (path, info)}, symbol, MONTH)
        bars.append(close)
        tapes.append(tape)
        evidence[symbol] = {
            "file": path.name,
            "sha256": info["sha256"],
            "bytes": info["bytes"],
        }
    return np.column_stack(bars), np.stack(tapes, axis=1), evidence


def members(bars, tape, end, uni, spec):
    import torch

    # This slice ends with the last minute closed at the decision boundary.
    x = features.patches(bars[: end + 1], tape[: end + 1], np.array([end]))
    x = features.normalize(x, spec["data"]["norm"])
    outputs, details = [], []
    selected = [row for row in spec["members"] if row["role"] == "fine"]
    check(
        [row["seed"] for row in selected] == [25101, 25107, 25113],
        "unexpected member seeds",
    )
    for row in selected:
        weights = train.read_weights(train.OUT / row["file"], row["sha256"])
        net = model.load(torch, weights).cpu()
        output = patch.predict(torch, net, x)
        outputs.append(output)
        uni_logits = output[uni].astype(np.float64)
        p_up = float(1 / (1 + np.exp(-np.clip(uni_logits[0], -80, 80))))
        upside, downside = (float(x) for x in 150 * np.logaddexp(0, uni_logits[3:]))
        details.append(
            {
                "seed": row["seed"],
                "selected_epoch": row["selected_epoch"],
                "weights_sha256": row["sha256"],
                "p_up": p_up,
                "conditional_upside_bp": upside,
                "conditional_downside_magnitude_bp": downside,
                "implied_gross_bp": p_up * upside - (1 - p_up) * downside,
            }
        )
    return model.decode(outputs), details


def ranking(saved, arm, targets, assets, eligible):
    gross, net, risk, flag = (
        saved[f"{arm}_{key}"] for key in ("pred", "net", "loss", "flag")
    )
    np.testing.assert_allclose(
        net, cost.after_cost(gross, cost.SLIP), rtol=0, atol=1e-8
    )
    # The old policy has its own selector. Only raw15 and cal15 use this risk charge.
    margin = net - 12.5 * risk if arm != "old" else net
    order = sorted(np.flatnonzero(eligible), key=lambda i: (-margin[i], i))
    if arm != "old":
        expected = np.zeros_like(eligible)
        expected[order[0]] = margin[order[0]] > 0
        np.testing.assert_array_equal(expected, flag)
    check(
        [asset for asset, allowed in zip(assets, eligible, strict=True) if allowed]
        == targets,
        "candidate cohort drift",
    )
    return [
        {
            "rank": rank,
            "asset": assets[i],
            "predicted_gross_bp": float(gross[i]),
            "predicted_net_bp": float(net[i]),
            "p_up": float(saved[f"{arm}_up"][i]),
            "p_dip": float(risk[i]),
            "p_after_cost_win": float(saved[f"{arm}_win"][i]) if arm != "old" else None,
            "margin_bp" if arm != "old" else "net_rank_bp": float(margin[i]),
            "selected": bool(flag[i]),
        }
        for rank, i in enumerate(order, 1)
    ]


def path_summary(close, end):
    trade = close[end + 1 : end + 242]
    entry = float(trade[0])

    def mark(price, ms, base):
        price = float(price)
        return {**time_record(ms), "close": price, "gross_bp": (price / base - 1) * 1e4}

    prior = float(close[end - 240])
    low = int(trade.argmin())
    high = int(trade.argmax())
    return {
        "prior_4h_start": {**time_record(TIME - 240 * MINUTE), "close": prior},
        "signal": mark(close[end], TIME, prior),
        "entry": mark(entry, TIME + MINUTE, entry),
        "exit": mark(trade[-1], TIME + 241 * MINUTE, entry),
        "adverse_close": mark(trade[low], TIME + (1 + low) * MINUTE, entry),
        "favorable_close": mark(trade[high], TIME + (1 + high) * MINUTE, entry),
        "post_entry_dip_at_least_50_bp": bool(trade[1:].min() <= entry * 0.995),
    }


def run():
    root = confirmation.OUT
    result_path = store.safe_path(root / "result.json")
    check(store.digest(result_path) == RESULT_SHA, "confirmation result hash mismatch")
    result = read_json(result_path)
    before = result["input"]
    evidence = {
        "forecasts.npz": result["forecasts"],
        "tickets.jsonl": result["tickets"],
        "archives.json": before["archives"],
    }
    for name, sha in evidence.items():
        check(
            store.digest(store.safe_path(root / name)) == sha,
            f"confirmation hash mismatch: {name}",
        )
    protocol = confirmation.plan()
    check(
        before["protocol"] == confirmation.LOCK
        and before["model"] == archive._model_digest(),
        "unbound protocol or model",
    )
    spec = read_json(train.OUT / "model.json")
    costs = protocol["costs"]
    check(
        (
            costs["ticket"],
            costs["fee_bps_each"],
            costs["slip_bps_each"],
            costs["stress_slip_bps_each"],
        )
        == (25, 10, 15, 30),
        "changed settlement assumptions",
    )
    assets = protocol["assets"]
    uni = assets.index("UNIUSDT")
    check(ROW % len(assets) == uni, "unexpected UNI slot")
    window = slice(ROW - uni, ROW - uni + len(assets))
    with np.load(store.safe_path(root / "forecasts.npz"), allow_pickle=False) as saved:
        fields = ("pred", "net", "up", "loss", "sd", "flag")
        keys = [f"{arm}_{field}" for arm in ARMS for field in fields]
        keys += ["raw15_win", "cal15_win", "timestamp", "eligible", "truth", "drop"]
        cohort = {key: saved[key][window] for key in keys}
    check(
        np.all(cohort["timestamp"] == TIME) and len(cohort["timestamp"]) == 8,
        "wrong incident cohort",
    )
    eligible = cohort["eligible"]
    ranks = {
        arm: ranking(cohort, arm, protocol["targets"], assets, eligible) for arm in ARMS
    }

    bars, tape, inputs = archives(protocol, root / "archives.json")
    elapsed = TIME - int(datetime(2026, 2, 1, tzinfo=UTC).timestamp() * 1000)
    end = elapsed // MINUTE - 1
    check(
        elapsed % MINUTE == 0 and end % 240 == 239, "decision is off the four-hour grid"
    )
    raw, seeds = members(bars, tape, end, uni, spec)
    replay = {"eligible": eligible, "old_flag": cohort["old_flag"]}
    model.attach(replay, raw, spec["correction"])
    parity = {}
    for arm in ("raw15", "cal15"):
        max_delta = {}
        for field in ("pred", "net", "sd", "up", "loss", "win"):
            key = f"{arm}_{field}"
            atol = (
                CPU_BP_ATOL if field in ("pred", "net", "sd") else CPU_PROBABILITY_ATOL
            )
            np.testing.assert_allclose(replay[key], cohort[key], rtol=0, atol=atol)
            max_delta[field] = float(np.max(np.abs(replay[key] - cohort[key])))
        np.testing.assert_array_equal(replay[f"{arm}_flag"], cohort[f"{arm}_flag"])
        saved_margin = cohort[f"{arm}_net"] - 12.5 * cohort[f"{arm}_loss"]
        replay_margin = replay[f"{arm}_net"] - 12.5 * replay[f"{arm}_loss"]
        margin_atol = CPU_BP_ATOL + 12.5 * CPU_PROBABILITY_ATOL
        np.testing.assert_allclose(
            replay_margin, saved_margin, rtol=0, atol=margin_atol
        )
        np.testing.assert_array_equal(
            replay_margin[eligible] > 0, saved_margin[eligible] > 0
        )
        parity[arm] = {
            "max_delta": max_delta,
            "max_margin_delta_bp": float(np.max(np.abs(replay_margin - saved_margin))),
            "uni_cpu_margin_bp": float(replay_margin[uni]),
            "uni_required_gross_bp_at_zero_margin": float(
                (12.5 * cohort[f"{arm}_loss"][uni] - cost.after_cost(0, cost.SLIP))
                / cost.FACTOR
            ),
        }

    paths = {
        asset: path_summary(bars[:, assets.index(asset)], end)
        for asset in ("BTCUSDT", "ETHUSDT", "UNIUSDT")
    }
    actual = paths["UNIUSDT"]
    with store.safe_path(root / "tickets.jsonl").open(encoding="utf-8") as ledger:
        tickets = [json.loads(line) for line in ledger]
    incident = [t for t in tickets if t["time"] == TIME and t["arm"] in ARMS]
    check(
        len(incident) == 1
        and incident[0]["arm"] == "raw15"
        and incident[0]["asset"] == "UNIUSDT",
        "unexpected incident tickets",
    )
    ticket = incident[0]
    for name in ("entry", "exit"):
        check(
            ticket[name + "_ms"] == actual[name]["ms"]
            and ticket[name] == actual[name]["close"],
            f"{name} differs from the pinned minute close",
        )
    np.testing.assert_allclose(
        [ticket["predicted_bp"], ticket["predicted_net_bp"], ticket["realized_bp"]],
        [
            cohort["raw15_pred"][uni],
            cohort["raw15_net"][uni],
            actual["exit"]["gross_bp"],
        ],
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        cohort["truth"][uni], actual["exit"]["gross_bp"], rtol=0, atol=1e-8
    )
    check(
        bool(cohort["drop"][uni]) == actual["post_entry_dip_at_least_50_bp"],
        "dip label differs",
    )
    settled = {}
    for name, slip in (("base", 0.0015), ("stress", 0.003)):
        cash = audit.settle(
            {"entry": actual["entry"]["close"], "exit": actual["exit"]["close"]}, slip
        )
        check(
            cash.keys() == ticket["cashflows"][name].keys(), "cash-flow fields differ"
        )
        for key, value in cash.items():
            np.testing.assert_allclose(
                value, ticket["cashflows"][name][key], rtol=0, atol=1e-8
            )
        settled[name] = cash
    return {
        "row": ROW,
        "decision": time_record(TIME),
        "chronology": "Close boundaries. Entry is next minute close, exit is 240 minutes after entry.",
        "archives": inputs,
        "confirmation_sha256": {"result.json": RESULT_SHA, **evidence},
        "model_sha256": before["model"],
        "cpu_parity": {
            "bp_atol": CPU_BP_ATOL,
            "probability_atol": CPU_PROBABILITY_ATOL,
            **parity,
        },
        "calibration": spec["correction"],
        "uni_members": seeds,
        "rankings": ranks,
        "close_paths": paths,
        "source_ticket": ticket,
        "independent_settlement": settled,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
